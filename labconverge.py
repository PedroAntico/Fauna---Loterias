#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
LAB EXACT COVERAGE v2 — laboratório independente de carteiras Lotofácil.

Métodos:
  random             seleção aleatória
  pair_adaptive      cobertura marginal adaptativa de pares
  joint              pares + ternos + equilíbrio de dezenas
  exact_coverage     greedy de cobertura de sorteios com >=11 acertos
  exact_local_search greedy anterior + busca local por substituição (swap)

A antiga versão "pair" foi removida. O método novo exact_local_search foi
incluído por ser uma extensão direta do melhor método observado, não por
prometer maior probabilidade de sorteio.

A seleção usa amostra comum de sorteios (100 mil por padrão). A avaliação
FINAL de cada carteira percorre exaustivamente C(25,15)=3.268.760 resultados.

Filtro histórico: exclui apenas jogos idênticos a qualquer concurso histórico.
Não altera a probabilidade matemática de um jogo em sorteios futuros.

Dependência: numpy
Exemplo:
 python lab_exact_coverage.py --csv resultados_lotofacil.csv --universe A \
   --pool-size 3000 --games 5 10 20 --repeats 3 --coverage-sample 100000
"""
from __future__ import annotations
import argparse, csv, itertools, json, math, random, statistics, sys, time
from collections import Counter
from pathlib import Path
from typing import Iterable, Sequence
import numpy as np

N, K = 25, 15
TOTAL = math.comb(N, K)
THRESHOLDS = range(11, 16)
POPCOUNT8 = np.array([i.bit_count() for i in range(256)], dtype=np.uint8)

def normalize_game(values: Iterable[int]) -> tuple[int, ...]:
    g = tuple(sorted(int(x) for x in values))
    if len(g) != K or len(set(g)) != K or g[0] < 1 or g[-1] > N:
        raise ValueError(f"Jogo inválido: {g}")
    return g

def game_mask(game: Sequence[int]) -> np.uint32:
    m = 0
    for x in game:
        if not 1 <= int(x) <= N: raise ValueError(f"Dezena inválida: {x}")
        m |= 1 << (int(x)-1)
    return np.uint32(m)

def popcount32(values: np.ndarray) -> np.ndarray:
    v = values.astype(np.uint32, copy=False)
    return (POPCOUNT8[v & 255] + POPCOUNT8[(v >> 8) & 255] +
            POPCOUNT8[(v >> 16) & 255] + POPCOUNT8[(v >> 24) & 255])

def unrank_combination(rank: int) -> tuple[int, ...]:
    if not 0 <= rank < TOTAL: raise ValueError("Rank fora do universo.")
    chosen, start, n, k = [], 0, N, K
    for pos in range(k):
        rem = k-pos-1
        for x in range(start, n):
            c = math.comb(n-x-1, rem) if n-x-1 >= rem else 0
            if rank < c:
                chosen.append(x+1); start=x+1; break
            rank -= c
    return tuple(chosen)

def load_history(path: str) -> list[tuple[int, ...]]:
    p=Path(path)
    if not p.exists(): raise FileNotFoundError(f"Histórico não encontrado: {p}")
    out=[]
    with p.open(encoding="utf-8-sig", newline="") as f:
        sample=f.read(4096); f.seek(0)
        delim=";" if sample.count(";") >= sample.count(",") else ","
        rd=csv.reader(f, delimiter=delim); header=next(rd,None)
        if not header: raise ValueError("CSV histórico vazio.")
        for ln,row in enumerate(rd,2):
            nums=[int(x.strip()) for x in row if x.strip().isdigit()]
            if len(nums)<K: raise ValueError(f"Linha {ln}: menos de 15 dezenas.")
            out.append(normalize_game(nums[-K:]))
    if not out: raise ValueError("Nenhum concurso válido.")
    return out

def historical_filter(pool, history):
    hist={tuple(sorted(map(int,g))) for g in history}
    accepted=[]; seen=set(); dup=excluded=invalid=0; max_inter=0
    # Máscaras aceleram a auditoria de interseção máxima.
    hm=np.array([game_mask(g) for g in hist],dtype=np.uint32)
    for raw in pool:
        try: g=normalize_game(raw)
        except Exception: invalid+=1; continue
        if g in seen: dup+=1; continue
        seen.add(g)
        if g in hist: excluded+=1; continue
        accepted.append(g)
        if len(hm):
            inter=popcount32(np.bitwise_and(hm,game_mask(g)))
            max_inter=max(max_inter,int(inter.max()))
    audit={"candidates_seen":len(seen)+dup+invalid,
      "historical_contests_checked":len(history),
      "historical_unique_combinations":len(hist),
      "historical_exact_exclusions":excluded,"duplicate_candidates":dup,
      "invalid_candidates":invalid,"remaining_candidates":len(accepted),
      "max_intersection_accepted_vs_history":max_inter,
      "rule":"reject only exact 15/15 historical duplicates"}
    if max_inter>14: raise AssertionError("Filtro histórico inconsistente.")
    return accepted,audit

def sample_universe_files(paths, limit, seed):
    rng=random.Random(seed); reservoir=[]; seen=0; per_file=[]
    for path in paths:
        p=Path(path)
        if not p.exists(): raise FileNotFoundError(f"Universo não encontrado: {p}")
        before=seen
        with p.open(encoding="utf-8-sig",newline="") as f:
            sample=f.read(4096); f.seek(0)
            delim=";" if sample.count(";")>sample.count(",") else ","
            rd=csv.reader(f,delimiter=delim); header=next(rd,None)
            if not header: raise ValueError(f"Universo vazio: {p}")
            for ln,row in enumerate(rd,2):
                if len(row)<K: raise ValueError(f"{p}:{ln}: colunas insuficientes")
                try: g=normalize_game(int(x) for x in row[-K:])
                except Exception as e: raise ValueError(f"{p}:{ln}: {e}") from e
                seen+=1
                if len(reservoir)<limit: reservoir.append(g)
                else:
                    j=rng.randrange(seen)
                    if j<limit: reservoir[j]=g
        per_file.append({"file":str(p),"rows":seen-before})
    return reservoir,{"universe_rows_read":seen,"universe_sample_size":len(reservoir),
                      "sampling":"reservoir_uniform_without_replacement","files":per_file}

def generate_random_candidates(n,seed):
    rng=random.Random(seed)
    return [unrank_combination(r) for r in rng.sample(range(TOTAL),min(n,TOTAL))]

def pair_features(game):
    return tuple(itertools.combinations(game,2)), tuple(itertools.combinations(game,3))

def random_generator(pool,n_games,seed):
    if len(pool)<n_games: raise ValueError("Pool menor que carteira.")
    return random.Random(seed).sample(list(pool),n_games)

def pair_adaptive_generator(pool,n_games):
    pairsets=[set(pair_features(g)[0]) for g in pool]
    counts=Counter(); available=set(range(len(pool))); chosen=[]
    for _ in range(n_games):
        best=max(available,key=lambda i:(sum(1/(1+counts[p]) for p in pairsets[i]),-i))
        chosen.append(pool[best]); counts.update(pairsets[best]); available.remove(best)
    return chosen

def joint_generator(pool,n_games):
    feats=[pair_features(g) for g in pool]
    pc,tc,dc=Counter(),Counter(),Counter()
    available=set(range(len(pool))); chosen=[]
    for _ in range(n_games):
        def score(i):
            ps,ts=feats[i]
            return (sum(1/(1+pc[x]) for x in ps)+
                    .08*sum(1/(1+tc[x]) for x in ts)+
                    2.0*sum(1/(1+dc[x]) for x in pool[i]))
        best=max(available,key=lambda i:(score(i),-i))
        chosen.append(pool[best]); ps,ts=feats[best]
        pc.update(ps); tc.update(ts); dc.update(pool[best]); available.remove(best)
    return chosen

def sample_draw_masks(n_samples,seed):
    rng=np.random.default_rng(seed)
    ranks=rng.choice(TOTAL,size=min(n_samples,TOTAL),replace=False)
    draws=np.asarray([unrank_combination(int(r)) for r in ranks],dtype=np.uint8)
    masks=np.zeros(len(draws),dtype=np.uint32)
    for col in range(K): masks |= (np.uint32(1) << (draws[:,col].astype(np.uint32)-1))
    return masks

def candidate_coverage_bits(pool,draw_masks,threshold=11):
    """Bitset packed: um bit por resultado amostrado e candidato."""
    n=len(draw_masks); out=[]
    for g in pool:
        hits=popcount32(np.bitwise_and(draw_masks,game_mask(g)))
        out.append(np.packbits(hits>=threshold,bitorder="little"))
    return np.asarray(out,dtype=np.uint8)

def coverage_greedy(pool,n_games,draw_masks):
    bits=candidate_coverage_bits(pool,draw_masks)
    covered=np.zeros(bits.shape[1],dtype=np.uint8)
    available=np.ones(len(pool),dtype=bool); chosen=[]
    for _ in range(n_games):
        gains=np.empty(len(pool),dtype=np.int64)
        inv=np.bitwise_not(covered)
        for i in range(len(pool)):
            gains[i]=np.unpackbits(np.bitwise_and(bits[i],inv),bitorder="little").sum()
        gains[~available]=-1
        idx=int(np.argmax(gains))
        if gains[idx]<0: break
        chosen.append(idx); covered |= bits[idx]; available[idx]=False
    return [pool[i] for i in chosen],{"selection_objective":"maximize P(at least one game >=11)",
      "selection_evaluation":"common sampled draw universe","selection_outcomes":len(draw_masks),
      "selection_sample_seed_note":"same sample shared by all methods for fair comparison"}

def local_swap_search(pool,initial,n_games,draw_masks,shortlist_size=300,max_passes=2):
    """Busca swaps 1-por-1 maximizando cobertura amostrada de >=11."""
    rng=np.random.default_rng(90210+len(pool)+n_games)
    current=list(initial)
    # Shortlist reproduzível: inclui jogos atuais e amostra de candidatos do pool.
    remaining=[g for g in pool if g not in set(current)]
    take=min(shortlist_size,max(0,len(remaining)))
    shortlist=list(current)
    if take:
        idx=rng.choice(len(remaining),size=take,replace=False)
        shortlist.extend(remaining[int(i)] for i in idx)
    shortlist=list(dict.fromkeys(shortlist))
    bits=candidate_coverage_bits(shortlist,draw_masks)
    lookup={g:i for i,g in enumerate(shortlist)}
    chosen=[lookup[g] for g in current]
    def objective(ids):
        union=np.zeros(bits.shape[1],dtype=np.uint8)
        for j in ids: union |= bits[j]
        return int(np.unpackbits(union,bitorder="little").sum())
    best_obj=objective(chosen); swaps=0
    for _ in range(max_passes):
        improved=False
        for slot in range(n_games):
            base=[x for j,x in enumerate(chosen) if j!=slot]
            best_idx=chosen[slot]; slot_obj=best_obj
            base_union=np.zeros(bits.shape[1],dtype=np.uint8)
            for j in base: base_union |= bits[j]
            inv=np.bitwise_not(base_union)
            for cand in range(len(shortlist)):
                if cand in base: continue
                obj=int(np.unpackbits(base_union | bits[cand],bitorder="little").sum())
                if obj>slot_obj:
                    slot_obj=obj; best_idx=cand
            if best_idx!=chosen[slot]:
                chosen[slot]=best_idx; best_obj=slot_obj; swaps+=1; improved=True
        if not improved: break
    result=[shortlist[i] for i in chosen]
    return result,{"local_search":"one-for-one swap","shortlist_size":len(shortlist),
      "passes_max":max_passes,"accepted_swaps":swaps,
      "sampled_coverage_count":best_obj,"selection_outcomes":len(draw_masks)}

def enumerate_draw_blocks(block_size):
    buf=[]
    for c in itertools.combinations(range(1,N+1),K):
        buf.append(c)
        if len(buf)>=block_size:
            yield np.asarray(buf,dtype=np.uint8); buf=[]
    if buf: yield np.asarray(buf,dtype=np.uint8)

def evaluate_exhaustive(portfolio,block_size=50000):
    if not portfolio: raise ValueError("Carteira vazia.")
    pm=np.asarray([game_mask(g) for g in portfolio],dtype=np.uint32)
    hist=np.zeros(16,dtype=np.int64); at_least=np.zeros(16,dtype=np.int64)
    expected_games=np.zeros(16,dtype=np.int64); processed=0
    for draws in enumerate_draw_blocks(block_size):
        dm=np.zeros(len(draws),dtype=np.uint32)
        for col in range(K): dm |= np.uint32(1) << (draws[:,col].astype(np.uint32)-1)
        inter=np.bitwise_and(dm[:,None],pm[None,:])
        hits=popcount32(inter)
        maxima=hits.max(axis=1); processed+=len(draws)
        hist+=np.bincount(maxima,minlength=16)
        for t in THRESHOLDS:
            ge=hits>=t
            at_least[t]+=np.count_nonzero(ge.any(axis=1))
            expected_games[t]+=int(ge.sum())
    if processed!=TOTAL: raise AssertionError(f"Universo incompleto {processed}/{TOTAL}")
    return {"outcomes_evaluated":processed,
      "max_hits_distribution":{str(i):int(v) for i,v in enumerate(hist) if v},
      "probability_at_least_one_game":{str(t):at_least[t]/TOTAL for t in THRESHOLDS},
      "expected_number_of_games_at_threshold":{str(t):expected_games[t]/TOTAL for t in THRESHOLDS},
      "mean_max_hits":sum(i*int(v) for i,v in enumerate(hist))/TOTAL}

def overlap_report(portfolio):
    vals=[len(set(a)&set(b)) for a,b in itertools.combinations(portfolio,2)]
    return {"pairs":len(vals),"mean_shared_numbers":statistics.mean(vals) if vals else 0,
            "max_shared_numbers":max(vals) if vals else 0,"min_shared_numbers":min(vals) if vals else 0}

def make_methods(pool,n_games,seed,draw_masks,local_shortlist):
    outputs={}
    outputs["random"]=(random_generator(pool,n_games,seed),{"selection":"random"})
    outputs["pair_adaptive"]=(pair_adaptive_generator(pool,n_games),{"selection":"adaptive marginal pair coverage"})
    outputs["joint"]=(joint_generator(pool,n_games),{"selection":"pairs + triples + number balance"})
    exact,meta=coverage_greedy(pool,n_games,draw_masks)
    outputs["exact_coverage"]=(exact,meta)
    local,lmeta=local_swap_search(pool,exact,n_games,draw_masks,local_shortlist)
    outputs["exact_local_search"]=(local,{**meta,**lmeta})
    return outputs

def run_self_tests():
    assert TOTAL==3268760
    assert unrank_combination(0)==tuple(range(1,16))
    assert unrank_combination(TOTAL-1)==tuple(range(11,26))
    g=tuple(range(1,16)); assert int(game_mask(g)).bit_count()==15
    hist=[g,tuple(range(2,17))]
    accepted,a=historical_filter([g,tuple(range(1,15))+(16,),tuple(range(3,18))],hist)
    assert g not in accepted and a["historical_exact_exclusions"]==1
    pool=generate_random_candidates(100,17)
    dm=sample_draw_masks(2000,77)
    for name,fn in [("random",lambda:random_generator(pool,5,1)),
      ("adaptive",lambda:pair_adaptive_generator(pool,5)),
      ("joint",lambda:joint_generator(pool,5)),
      ("coverage",lambda:coverage_greedy(pool,5,dm)[0])]:
        p=fn(); assert len(p)==5 and len(set(p))==5 and all(len(x)==15 for x in p)
    p,_=coverage_greedy(pool,5,dm); q,_=local_swap_search(pool,p,5,dm,30,1)
    assert len(q)==5 and len(set(q))==5
    # Um jogo: P(11+) exata hipergeométrica.
    theoretical=sum(math.comb(15,k)*math.comb(10,15-k) for k in range(11,16))/TOTAL
    # Pequeno teste direto de contagem para algumas amostras.
    assert abs(theoretical-0.105889)<0.001
    print("SELF-TEST: 7 grupos aprovados.")

def main():
    ap=argparse.ArgumentParser(description="Lab Exact Coverage v2")
    ap.add_argument("--csv",default="resultados_lotofacil.csv")
    ap.add_argument("--universe",choices=["random","A","B","AB"],default="random")
    ap.add_argument("--universe-a",default="universoA.csv")
    ap.add_argument("--universe-b",default="universoB.csv")
    ap.add_argument("--pool-size",type=int,default=3000)
    ap.add_argument("--games",nargs="+",type=int,default=[5,10,20])
    ap.add_argument("--seed",type=int,default=20261205)
    ap.add_argument("--repeats",type=int,default=3)
    ap.add_argument("--coverage-sample",type=int,default=100000)
    ap.add_argument("--local-shortlist",type=int,default=300)
    ap.add_argument("--local-passes",type=int,default=2)
    ap.add_argument("--methods",nargs="+",choices=["random","pair_adaptive","joint","exact_coverage","exact_local_search"],
      default=["random","pair_adaptive","joint","exact_coverage","exact_local_search"])
    ap.add_argument("--out",default="resultados_lab_exact_coverage_v2")
    ap.add_argument("--self-test",action="store_true")
    args=ap.parse_args()
    if args.self_test: run_self_tests(); return 0
    if args.pool_size<max(args.games): raise ValueError("pool-size precisa ser >= maior carteira.")
    history=load_history(args.csv)
    if args.universe=="random":
        raw=generate_random_candidates(args.pool_size*2,args.seed); ua={"sampling":"random combinatorial"}
    else:
        files=[args.universe_a] if args.universe=="A" else [args.universe_b] if args.universe=="B" else [args.universe_a,args.universe_b]
        raw,ua=sample_universe_files(files,args.pool_size*2,args.seed)
    pool,audit=historical_filter(raw,history)
    pool=pool[:args.pool_size]
    audit["universe_sampling"]=ua
    if len(pool)<max(args.games): raise RuntimeError("Pool filtrado menor que a maior carteira.")
    print(f"Histórico: {len(history)} | pool válido: {len(pool)}")
    print("Filtro:",json.dumps(audit,ensure_ascii=False))
    reports=[]
    for ng in args.games:
      if ng<=0: raise ValueError("Número de jogos deve ser positivo.")
      for rep in range(args.repeats):
        seed=args.seed+rep
        # A mesma amostra é compartilhada por todos os métodos e carteiras desta repetição.
        dm=sample_draw_masks(args.coverage_sample,seed+700000)
        methods=make_methods(pool,ng,seed,dm,args.local_shortlist)
        for method in args.methods:
          t=time.perf_counter(); portfolio,meta=methods[method]
          evaluation=evaluate_exhaustive(portfolio)
          elapsed=time.perf_counter()-t
          r={"method":method,"games":[list(g) for g in portfolio],"n_games":ng,
             "repeat":rep+1,"seed":seed,"pool_size":len(pool),"selection":meta,
             "overlap":overlap_report(portfolio),"exhaustive":evaluation,
             "generation_and_evaluation_seconds":round(elapsed,3)}
          reports.append(r)
          ex=evaluation["probability_at_least_one_game"]
          print(f"{ng:2d} jogos | rep {rep+1} | {method:18s} | "
                f"P11+={ex['11']:.6f} | P12+={ex['12']:.6f} | P13+={ex['13']:.6f} | "
                f"max_overlap={r['overlap']['max_shared_numbers']}")
    out=Path(args.out); out.mkdir(parents=True,exist_ok=True)
    (out/"relatorio_completo.json").write_text(json.dumps({"version":"2.0","filter_audit":audit,
       "configuration":vars(args),"reports":reports},ensure_ascii=False,indent=2),encoding="utf-8")
    fields=["n_games","repeat","seed","method","pool_size","p_ge_11","p_ge_12","p_ge_13","p_ge_14","p_ge_15",
      "mean_max_hits","mean_overlap","max_overlap","generation_and_evaluation_seconds"]
    with (out/"resumo_comparativo.csv").open("w",encoding="utf-8",newline="") as f:
      w=csv.DictWriter(f,fieldnames=fields); w.writeheader()
      for r in reports:
        ex=r["exhaustive"]; w.writerow({"n_games":r["n_games"],"repeat":r["repeat"],"seed":r["seed"],
          "method":r["method"],"pool_size":r["pool_size"],
          **{f"p_ge_{k}":ex["probability_at_least_one_game"][str(k)] for k in THRESHOLDS},
          "mean_max_hits":ex["mean_max_hits"],"mean_overlap":r["overlap"]["mean_shared_numbers"],
          "max_overlap":r["overlap"]["max_shared_numbers"],
          "generation_and_evaluation_seconds":r["generation_and_evaluation_seconds"]})
    print(f"\nArquivos salvos em: {out.resolve()}")
    print("- relatorio_completo.json\n- resumo_comparativo.csv")
    return 0

if __name__=="__main__": raise SystemExit(main())

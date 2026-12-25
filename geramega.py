#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
MEGA-SENA LAB v2.3
Correções: restrições rígidas, seleção gulosa de diversidade (não é DPP),
Annealing validado, entropia correta, backtest OOS, walk-forward,
Monte Carlo em teste intocado e ausência de fallback sintético automático.

A Mega-Sena é aleatória. Estatísticas históricas não garantem vantagem futura.
"""
import csv, math, random, hashlib, warnings
from pathlib import Path
from itertools import combinations
from collections import Counter, defaultdict
import numpy as np
from scipy.stats import hypergeom, binomtest

warnings.filterwarnings("ignore")
VERSION="2.3"
N=60
K=6
PRIMES={2,3,5,7,11,13,17,19,23,29,31,37,41,43,47,53,59}
FIB={1,2,3,5,8,13,21,34,55}
QUADS={"q1":set(range(1,16)),"q2":set(range(16,31)),
       "q3":set(range(31,46)),"q4":set(range(46,61))}
FILTER_LIMITS={"pares":(0,6),"primos":(0,6),"fibonacci":(0,6),
 "soma":(21,345),"amplitude":(5,59),"consecutivos":(0,5),
 "q1":(0,6),"q2":(0,6),"q3":(0,6),"q4":(0,6)}
FILTERS=list(FILTER_LIMITS)
PRIZE_FALLBACK={4:900.0,5:40000.0,6:3500000.0}
COST=5.0
SEED=20261225

def parse_numbers(s):
    if not s.strip(): return []
    vals=[int(x) for x in s.replace(";",",").replace(" ",",").split(",") if x.strip()]
    if len(vals)!=len(set(vals)): raise ValueError("Dezenas repetidas.")
    if any(x<1 or x>60 for x in vals): raise ValueError("Dezenas devem estar entre 1 e 60.")
    return sorted(vals)

def normalize_constraints(fixed=None,semi=None,excluded=None,min_semi=0,max_semi=None):
    f,s,e=set(fixed or []),set(semi or []),set(excluded or [])
    if f&e: raise ValueError(f"Dezenas fixas também excluídas: {sorted(f&e)}")
    if f&s or s&e: raise ValueError("Uma dezena não pode ser fixa, semifixa ou excluída simultaneamente.")
    if len(f)>6: raise ValueError("Máximo de seis fixas.")
    if max_semi is None: max_semi=len(s)
    if min_semi<0 or max_semi<min_semi or max_semi>len(s):
        raise ValueError("Limites de semifixas inválidos.")
    if len(f)+min_semi>6: raise ValueError("Fixas + mínimo de semifixas ultrapassam seis.")
    max_semi=min(max_semi,6-len(f))
    if 60-len(f)-len(s)-len(e)<6-len(f)-min_semi:
        raise ValueError("Dezenas disponíveis insuficientes.")
    return sorted(f),sorted(s),sorted(e),min_semi,max_semi

def feature(g,name):
    d=sorted(g)
    if name=="pares": return sum(x%2==0 for x in d)
    if name=="primos": return sum(x in PRIMES for x in d)
    if name=="fibonacci": return sum(x in FIB for x in d)
    if name=="soma": return sum(d)
    if name=="amplitude": return d[-1]-d[0]
    if name=="consecutivos": return sum(d[i+1]-d[i]==1 for i in range(5))
    if name in QUADS: return sum(x in QUADS[name] for x in d)
    raise KeyError(name)

def valid_game(g,fixed=None,semi=None,excluded=None,min_semi=0,max_semi=None,ranges=None):
    try: d=[int(x) for x in g]
    except (ValueError,TypeError): return False
    if len(d)!=6 or len(set(d))!=6 or any(x<1 or x>60 for x in d): return False
    s=set(d); f=set(fixed or []); sm=set(semi or []); ex=set(excluded or [])
    if not f<=s or s&ex: return False
    if max_semi is None: max_semi=len(sm)
    if not min_semi<=len(s&sm)<=max_semi: return False
    if ranges:
        for name,(lo,hi) in ranges.items():
            v=feature(d,name)
            if not lo<=v<=hi: return False
    return True

def validate_portfolio(portfolio,**kwargs):
    seen=set()
    for g in portfolio:
        key=tuple(sorted(g))
        if key in seen: return False,f"Jogo duplicado: {key}"
        if not valid_game(key,**kwargs): return False,f"Jogo inválido: {key}"
        seen.add(key)
    return True,"OK"

def load_results(filename="resultados_megasena.csv"):
    p=Path(filename)
    if not p.exists():
        print(f"ERRO: {filename} não encontrado. Nenhum histórico sintético será criado.")
        return []
    rows=[]
    with p.open(encoding="utf-8-sig",newline="") as f:
        for r in list(csv.reader(f,delimiter=";"))[1:]:
            if len(r)<8: continue
            try:
                no=int(r[0]); ds=sorted(int(x) for x in r[2:8])
                if len(set(ds))!=6 or min(ds)<1 or max(ds)>60: continue
                rows.append({"concurso":no,"data":r[1],"dezenas":ds})
            except (ValueError,TypeError): continue
    by_no={x["concurso"]:x for x in rows}
    rows=[by_no[k] for k in sorted(by_no)]
    if rows:
        print(f"Carregados {len(rows)} concursos; último={rows[-1]['concurso']}; SHA256={hashlib.sha256(p.read_bytes()).hexdigest()[:16]}")
    return rows

def load_prizes(filename="premios_megasena.csv"):
    p=Path(filename); out={}
    if not p.exists():
        print("Aviso: sem CSV de premiações; usando valores aproximados.")
        return out
    with p.open(encoding="utf-8-sig",newline="") as f:
        for r in list(csv.reader(f,delimiter=";"))[1:]:
            if len(r)<4: continue
            try: out[int(r[0])]={4:float(r[1].replace(",",".")),5:float(r[2].replace(",",".")),6:float(r[3].replace(",","."))}
            except (ValueError,TypeError): pass
    print(f"Premiações carregadas: {len(out)} concursos")
    return out

def mask(g):
    m=0
    for x in g: m|=1<<int(x)
    return m

def hits(m1,m2): return (m1&m2).bit_count()
def pairs(g): return set(combinations(sorted(g),2))

class Generator:
    def __init__(self,seed=None): self.rng=random.Random(seed)
    def one(self,fixed=None,semi=None,min_semi=0,max_semi=None,excluded=None,ranges=None,attempts=500):
        f,s,e,mi,ma=normalize_constraints(fixed,semi,excluded,min_semi,max_semi)
        fs,ss,es=set(f),set(s),set(e)
        rest=sorted(set(range(1,61))-fs-ss-es)
        for _ in range(attempts):
            ns=self.rng.randint(mi,ma)
            nr=6-len(fs)-ns
            chosen=(self.rng.sample(sorted(ss),ns) if ns else [])
            chosen+=self.rng.sample(rest,nr) if nr else []
            g=sorted(fs|set(chosen))
            if valid_game(g,f,s,e,mi,ma,ranges): return g
        return None
    def pool(self,n,**kw):
        out=[]; seen=set()
        for _ in range(n):
            g=self.one(**kw)
            if g is not None and tuple(g) not in seen:
                seen.add(tuple(g)); out.append(g)
        return out

def select_diverse(pool,n,penalty=.15):
    """Heurística gulosa de cobertura/diversidade; substitui o DPP incorreto."""
    rem=list(pool); chosen=[]; covered=set()
    while rem and len(chosen)<n:
        best_i=None; best_score=-1e99
        for i,g in enumerate(rem):
            new=len(pairs(g)-covered)
            overlap=max((len(set(g)&set(x)) for x in chosen),default=0)
            score=new-penalty*overlap
            if score>best_score: best_i,best_score=i,score
        g=rem.pop(best_i); chosen.append(g); covered|=pairs(g)
    return chosen

def anti_human(g):
    score=0.0
    if sum(x<=31 for x in g)>=4: score-=1
    d=sorted(g); run=longest=1
    for i in range(5):
        if d[i+1]-d[i]==1: run+=1; longest=max(longest,run)
        else: run=1
    if longest>=3: score-=1
    if sum(x%5==0 for x in d)>=3: score-=.5
    return score

def fitness(portfolio):
    if not portfolio: return -1e12
    covered=set()
    for g in portfolio: covered|=pairs(g)
    pair_cov=len(covered)/math.comb(60,2)
    ms=[mask(g) for g in portfolio]
    ov=[hits(ms[i],ms[j]) for i in range(len(ms)) for j in range(i+1,len(ms))]
    diversity=1-(float(np.mean(ov)) if ov else 0)/6
    freq=np.zeros(60)
    for g in portfolio:
        for x in g: freq[x-1]+=1
    p=freq[freq>0]/freq.sum()
    entropy=-float(np.sum(p*np.log2(p)))/math.log2(60) if len(p) else 0
    ah=float(np.mean([anti_human(g) for g in portfolio]))
    ah=max(0,min(1,1+ah/2.5))
    return .35*pair_cov+.30*diversity+.25*entropy+.10*ah

class PortfolioOptimizer:
    def __init__(self,contests,premios=None,seed=SEED):
        self.contests=contests; self.premios=premios or {}
        self.seed=seed; self.rng=random.Random(seed); self.gen=Generator(seed)
    def anneal(self,initial,fixed=None,semi=None,min_semi=0,max_semi=None,excluded=None,ranges=None,steps=400):
        kw=dict(fixed=fixed or [],semi=semi or [],excluded=excluded or [],
                min_semi=min_semi,max_semi=max_semi,ranges=ranges)
        current=[g[:] for g in initial]
        ok,msg=validate_portfolio(current,**kw)
        if not ok: raise ValueError("Carteira inicial inválida: "+msg)
        score=fitness(current); best=[g[:] for g in current]; bestscore=score
        for step in range(max(0,steps)):
            t=.03*(.0005/.03)**(step/max(1,steps))
            idx=self.rng.randrange(len(current))
            candidate_game=self.gen.one(fixed,semi,min_semi,max_semi,excluded,ranges,attempts=150)
            if candidate_game is None or candidate_game in current: continue
            candidate=[g[:] for g in current]; candidate[idx]=candidate_game
            ok,_=validate_portfolio(candidate,**kw)
            if not ok: continue
            newscore=fitness(candidate); delta=newscore-score
            if delta>=0 or (t>0 and self.rng.random()<math.exp(max(-700,delta/t))):
                current,score=candidate,newscore
                if score>bestscore: best,bestscore=[g[:] for g in current],score
        return best
    def optimize(self,n_games=5,n_candidates=5000,fixed=None,ranges=None,
                 semifixed=None,min_semifixed=0,max_semifixed=None,excluded=None,
                 use_annealing=True,annealing_steps=400):
        f,s,e,mi,ma=normalize_constraints(fixed,semifixed,excluded,min_semifixed,max_semifixed)
        pool=self.gen.pool(n_candidates,fixed=f,semi=s,min_semi=mi,max_semi=ma,excluded=e,ranges=ranges)
        if len(pool)<n_games:
            raise RuntimeError(f"Pool válido insuficiente: {len(pool)} para {n_games}. Aumente candidatos ou flexibilize filtros.")
        port=select_diverse(pool,n_games)
        if use_annealing:
            port=self.anneal(port,f,s,mi,ma,e,ranges,annealing_steps)
        ok,msg=validate_portfolio(port,fixed=f,semi=s,excluded=e,min_semi=mi,max_semi=ma,ranges=ranges)
        if not ok: raise AssertionError(msg)
        return sorted([sorted(g) for g in port])

def backtest(portfolio,test,premios=None,cost=COST):
    premios=premios or {}
    per_bet={4:0,5:0,6:0}; contests_hit={4:0,5:0,6:0}; gross=0.0
    if not portfolio or not test:
        return dict(n_bets=0,n_contests=len(test),per_bet=per_bet,contests_hit=contests_hit,gross=0,cost=0,roi=0,lift=1)
    masks=[mask(g) for g in portfolio]
    for draw in test:
        dm=mask(draw["dezenas"]); prize=premios.get(draw["concurso"],PRIZE_FALLBACK)
        best=0
        for pm in masks:
            h=hits(pm,dm); best=max(best,h)
            if h>=4: per_bet[h]+=1; gross+=float(prize.get(h,0))
        for tier in (4,5,6):
            if best>=tier: contests_hit[tier]+=1
    nb=len(portfolio)*len(test); total_cost=nb*cost
    p_single=float(sum(hypergeom.pmf(k,60,6,6) for k in range(4,7)))
    rate=sum(per_bet.values())/nb
    return dict(n_bets=nb,n_contests=len(test),per_bet=per_bet,contests_hit=contests_hit,
                gross=gross,cost=total_cost,roi=(gross-total_cost)/total_cost*100,
                lift=rate/p_single if p_single else 1)

def print_bt(r,title="BACKTEST"):
    print(f"\n{title}: apostas={r['n_bets']} concursos={r['n_contests']}")
    print(f"Por aposta: quadras={r['per_bet'][4]} quinas={r['per_bet'][5]} senas={r['per_bet'][6]}")
    print(f"Concursos com 4+/5+/6: {r['contests_hit'][4]}/{r['contests_hit'][5]}/{r['contests_hit'][6]}")
    print(f"Lift por aposta 4+={r['lift']:.3f}x | prêmio=R${r['gross']:,.2f} | custo=R${r['cost']:,.2f} | ROI={r['roi']:+.2f}%")

class PredictiveRanking:
    def __init__(self,contests): self.contests=contests
    def run(self,block_sizes=(50,100,200,500)):
        out={}
        for size in block_sizes:
            print(f"\nBLOCOS DE {size}")
            for filt in FILTERS:
                series=np.array([feature(c["dezenas"],filt) for c in self.contests],float)
                nb=len(series)//size
                if nb<3: continue
                blocks=[series[i*size:(i+1)*size] for i in range(nb)]
                for strategy in ("reversao","tendencia"):
                    ok=total=0
                    for i in range(1,len(blocks)):
                        prev=float(np.mean(blocks[i-1])); curr=float(np.mean(blocks[i]))
                        hist=float(np.mean(series[:i*size])); total+=1
                        hit=((prev>hist and curr<prev) or (prev<=hist and curr>prev)) if strategy=="reversao" else ((prev>hist and curr>prev) or (prev<hist and curr<prev))
                        ok+=int(hit)
                    pv=binomtest(ok,total,.5,alternative="greater").pvalue if total else 1
                    out[(filt,strategy,size)]={"accuracy":ok/max(1,total),"success":ok,"total":total,"p":pv}
                    print(f"{filt:14} {strategy:10} {100*ok/max(1,total):5.1f}% {ok}/{total} p={pv:.4f}")
        return out

def monte_carlo_patterns(contests,n_sim=100,seed=SEED,block_sizes=(50,100,200)):
    real=PredictiveRanking(contests).run(block_sizes)
    rng=np.random.default_rng(seed); sims=defaultdict(list)
    for _ in range(n_sim):
        fake=[{"dezenas":sorted(map(int,rng.choice(np.arange(1,61),6,replace=False)))} for _ in contests]
        for key,val in PredictiveRanking(fake).run(block_sizes).items(): sims[key].append(val["accuracy"])
    print("\nREAL VS MONTE CARLO")
    for key,val in real.items():
        a=np.asarray(sims[key]); p=(np.sum(a>=val["accuracy"])+1)/(len(a)+1)
        print(f"{key}: real={val['accuracy']:.3f} MC={a.mean():.3f} p_emp={p:.4f}")
    return real,sims

def test_next_contest(contests,min_history=200):
    for filt in FILTERS:
        x=np.array([feature(c["dezenas"],filt) for c in contests],float); rev=trend=tot=0
        for t in range(min_history,len(x)-1):
            short=np.mean(x[max(0,t-19):t+1]); long=np.mean(x[:t+1]); cur=x[t]; nxt=x[t+1]; tot+=1
            rev+=int((short>long and nxt<cur) or (short<=long and nxt>cur))
            trend+=int((short>long and nxt>cur) or (short<long and nxt<cur))
        print(f"{filt:14} reversão={100*rev/max(1,tot):.1f}% tendência={100*trend/max(1,tot):.1f}% n={tot}")

class StructuralPredictor:
    def __init__(self,contests): self.contests=contests
    def ranges(self,method="recent"):
        out={}
        for name,(lo,hi) in FILTER_LIMITS.items():
            x=np.array([feature(c["dezenas"],name) for c in self.contests],float)
            if not len(x): out[name]=(lo,hi); continue
            if method=="ipe":
                short=np.mean(x[-20:]); long=np.mean(x[-200:]); center=round(short)
                a,b=(center,center) if long and abs((short-long)/long*100)>10 else (center-1,center+1)
            else:
                a=int(np.floor(np.percentile(x[-50:],25))); b=int(np.ceil(np.percentile(x[-50:],75)))
            out[name]=(max(lo,min(hi,a)),max(max(lo,min(hi,a)),min(hi,b)))
            print(f"{name:14}: {out[name]}")
        return out

def walk_forward(contests,train_size=1000,test_size=100,step=50,premios=None):
    results=[]; start=train_size; fold=0
    while start+test_size<=len(contests):
        fold+=1; train=contests[start-train_size:start]; test=contests[start:start+test_size]
        try:
            ranges=StructuralPredictor(train).ranges("recent")
            opt=PortfolioOptimizer(train,premios,SEED+fold)
            p=opt.optimize(5,2500,ranges=ranges,annealing_steps=200)
            r=backtest(p,test,premios); results.append(r)
            print(f"Fold {fold} concursos {test[0]['concurso']}-{test[-1]['concurso']} ROI={r['roi']:+.1f}% 4/5/6={r['per_bet'][4]}/{r['per_bet'][5]}/{r['per_bet'][6]}")
        except Exception as e: print(f"Fold {fold}: {e}")
        start+=step
    if results:
        print(f"Resumo: folds={len(results)} ROI médio={np.mean([x['roi'] for x in results]):+.2f}%")
    return results

def search_fixed_oos(contests,n_fixed=2,top_n=20,train_size=1500,premios=None):
    if train_size>=len(contests): print("Histórico insuficiente para OOS."); return []
    train,test=contests[:train_size],contests[train_size:]
    counts=Counter()
    for c in train: counts.update(combinations(c["dezenas"],n_fixed))
    candidates=[x for x,_ in counts.most_common(60)]
    results=[]
    for i,fixed in enumerate(candidates):
        try:
            opt=PortfolioOptimizer(train,premios,SEED+i)
            p=opt.optimize(5,1800,fixed=list(fixed),annealing_steps=150)
            results.append((fixed,counts[fixed],backtest(p,test,premios)))
        except Exception: continue
    results.sort(key=lambda x:(x[2]["per_bet"][6],x[2]["per_bet"][5],x[2]["per_bet"][4],x[2]["roi"]),reverse=True)
    for i,(f,n,r) in enumerate(results[:top_n],1):
        print(f"{i:2}. {f} treino={n} | quadras={r['per_bet'][4]} quinas={r['per_bet'][5]} senas={r['per_bet'][6]} ROI={r['roi']:+.1f}%")
    return results

def analyze_cycles(contests):
    alln=set(range(1,61)); seen=set(); current=[]
    for c in reversed(contests):
        seen.update(c["dezenas"]); current.append(c["concurso"])
        if seen==alln: break
    print(f"Ciclo atual: {len(current)} concursos | dezenas ausentes={sorted(alln-seen)}")
    cycles=[]; seen=set(); count=0
    for c in contests:
        seen.update(c["dezenas"]); count+=1
        if seen==alln: cycles.append(count); seen=set(); count=0
    if cycles: print(f"Ciclos completos={len(cycles)} média={np.mean(cycles):.1f} mediana={np.median(cycles):.1f}")
    return cycles

def monte_carlo_portfolios(contests,n_sim=200,premios=None):
    if len(contests)<300: print("Histórico insuficiente."); return None
    split=int(len(contests)*.70); train,test=contests[:split],contests[split:]
    model=PortfolioOptimizer(train,premios,SEED).optimize(5,3000,annealing_steps=250)
    mr=backtest(model,test,premios); random_results=[]
    rng=random.Random(SEED+1)
    for i in range(n_sim):
        gen=Generator(rng.randrange(1,2**31)); pool=gen.pool(500)
        if len(pool)>=5: random_results.append(backtest(rng.sample(pool,5),test,premios))
    if not random_results: print("Não foi possível gerar controles aleatórios."); return None
    rois=np.array([x["roi"] for x in random_results])
    p=(np.sum(rois>=mr["roi"])+1)/(len(rois)+1)
    print_bt(mr,"MODELO — TESTE INTACTO")
    print(f"Carteiras aleatórias: ROI médio={rois.mean():+.2f}% desvio={rois.std(ddof=1):.2f} percentil={100*np.mean(rois<=mr['roi']):.1f}% p_emp={p:.4f}")
    return mr,random_results

def ask_int(prompt,default,lo=None,hi=None):
    v=int(input(f"{prompt} [{default}]: ").strip() or default)
    if lo is not None and v<lo: raise ValueError(f"Mínimo: {lo}")
    if hi is not None and v>hi: raise ValueError(f"Máximo: {hi}")
    return v

def ask_ranges():
    if input("Aplicar filtros estruturais? (s/N): ").strip().lower()!="s": return None
    out={}
    for name,(lo,hi) in FILTER_LIMITS.items():
        raw=input(f"{name} min,max [{lo},{hi}] (ENTER ignora): ").strip()
        if raw:
            a,b=map(int,raw.replace(";",",").split(","))
            if a>b or a<lo or b>hi: raise ValueError(f"Faixa inválida para {name}.")
            out[name]=(a,b)
    return out or None

def generate_menu(contests,premios):
    fixed=parse_numbers(input("Fixas: ")); semi=parse_numbers(input("Semifixas: "))
    mi=ask_int("Mínimo semifixas",0,0,len(semi)) if semi else 0
    ma=ask_int("Máximo semifixas",len(semi),mi,len(semi)) if semi else 0
    excluded=parse_numbers(input("Excluídas: ")); ranges=ask_ranges()
    ng=ask_int("Quantidade de jogos",5,1,100)
    nc=ask_int("Candidatos",5000,ng,100000)
    steps=ask_int("Passos Annealing",300,0,10000)
    opt=PortfolioOptimizer(contests,premios,SEED)
    p=opt.optimize(ng,nc,fixed,ranges,semi,mi,ma,excluded,True,steps)
    for i,g in enumerate(p,1): print(f"{i:02}. "+" ".join(f"{x:02}" for x in g))
    ok,msg=validate_portfolio(p,fixed=fixed,semi=semi,excluded=excluded,min_semi=mi,max_semi=ma,ranges=ranges)
    print(f"Validação: {msg} | Fitness descritivo={fitness(p):.6f}")
    return p

def main():
    print("="*68); print(f"MEGA-SENA LAB v{VERSION}"); print("="*68)
    file=input("Arquivo resultados [resultados_megasena.csv]: ").strip() or "resultados_megasena.csv"
    contests=load_results(file)
    if not contests: return
    prizes=load_prizes(input("Arquivo prêmios [premios_megasena.csv]: ").strip() or "premios_megasena.csv")
    while True:
        print("""
1. Gerar carteira otimizada
2. Backtest temporal treino/teste
3. Ranking de poder preditivo
4. Controle Monte Carlo dos padrões
5. Teste concurso a concurso
6. Structural Predictor
7. Walk-forward Structural Predictor
8. Buscar melhores fixas OOS
9. Buscar melhores pares OOS
10. Buscar melhores trincas OOS
11. Análise de ciclos
12. Monte Carlo de carteiras em teste intocado
0. Sair""")
        op=input("Escolha: ").strip()
        try:
            if op=="1": generate_menu(contests,prizes)
            elif op=="2":
                split=ask_int("Concursos no treino",int(len(contests)*.7),100,len(contests)-1)
                ng=ask_int("Jogos",5,1,100); nc=ask_int("Candidatos",3000,ng,100000)
                opt=PortfolioOptimizer(contests[:split],prizes,SEED)
                p=opt.optimize(ng,nc)
                print_bt(backtest(p,contests[split:],prizes),"BACKTEST OOS")
            elif op=="3":
                raw=input("Blocos [50,100,200,500]: ").strip()
                PredictiveRanking(contests).run(tuple(map(int,raw.split(","))) if raw else (50,100,200,500))
            elif op=="4": monte_carlo_patterns(contests,ask_int("Simulações",100,1,5000))
            elif op=="5": test_next_contest(contests,ask_int("Histórico mínimo",200,1))
            elif op=="6":
                method="ipe" if input("Método 1=recente, 2=IPE [1]: ").strip()=="2" else "recent"
                StructuralPredictor(contests).ranges(method)
            elif op=="7":
                walk_forward(contests,ask_int("Treino",1000,100),ask_int("Teste",100,1),ask_int("Passo",50,1),prizes)
            elif op=="8":
                nf=ask_int("Quantidade fixas",2,1,3); split=ask_int("Tamanho treino",int(len(contests)*.7),100,len(contests)-1)
                search_fixed_oos(contests,nf,20,split,prizes)
            elif op=="9":
                split=ask_int("Tamanho treino",int(len(contests)*.7),100,len(contests)-1); search_fixed_oos(contests,2,20,split,prizes)
            elif op=="10":
                split=ask_int("Tamanho treino",int(len(contests)*.7),100,len(contests)-1); search_fixed_oos(contests,3,20,split,prizes)
            elif op=="11": analyze_cycles(contests)
            elif op=="12": monte_carlo_portfolios(contests,ask_int("Carteiras aleatórias",200,10,10000),prizes)
            elif op=="0": break
            else: print("Opção inválida.")
        except KeyboardInterrupt: print("Operação interrompida.")
        except Exception as e: print(f"ERRO: {type(e).__name__}: {e}")

if __name__=="__main__": main()

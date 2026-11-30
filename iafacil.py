#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""IAFACIL 2.1 — orquestrador para facilv40 v49.9 e labfacil v3.2.

Não há evidência de previsibilidade de sorteios independentes. Scores são
heurísticas; validação cronológica é separada da geração final.
"""
from __future__ import annotations
import csv
import json
import math
import os
import random
from collections import Counter
from pathlib import Path
from itertools import combinations
import numpy as np

BASE = Path(__file__).resolve().parent
try:
    import facilv40 as gen
    import labfacil as lab
except ImportError as exc:
    raise SystemExit(f"Dependência ausente: {exc}. Coloque os 3 scripts na mesma pasta.")

VERSION = '2.1.0'
WINDOWS = (10, 25, 50, 100, 200)


def read_contests():
    data = lab.load_all_contests('resultados_lotofacil.csv', verbose=True)
    if not data:
        raise RuntimeError('Coloque resultados_lotofacil.csv na mesma pasta.')
    data = lab.dedupe_contests(data)
    check = lab.validate_contests(data)
    if check['blocking']:
        raise ValueError('Histórico inválido: ' + '; '.join(check['blocking'][:5]))
    for msg in check['warnings'][:5]:
        print('⚠️', msg)
    return data


def features(contests, idx):
    """Somente dados anteriores ao índice idx: nenhuma fuga temporal."""
    history = contests[:idx]
    if not history:
        raise ValueError('Histórico insuficiente')
    counts = np.zeros(25, dtype=float)
    for c in history[-200:]:
        for d in c['dezenas']:
            counts[d-1] += 1
    last = set(history[-1]['dezenas'])
    gaps = np.zeros(25, dtype=float)
    for d in range(1, 26):
        for age, c in enumerate(reversed(history)):
            if d in c['dezenas']:
                gaps[d-1] = age
                break
        else:
            gaps[d-1] = len(history)
    # Features invariantes por dezena + contexto. Valores normalizados no treino.
    out = np.zeros((25, 12), dtype=float)
    for d in range(1, 26):
        j = d - 1
        freq = []
        for w in WINDOWS:
            h = history[-w:]
            freq.append(sum(d in c['dezenas'] for c in h) / len(h))
        out[j] = [*freq, min(gaps[j], 50)/50, float(d in last),
                  d/25, float(d % 2 == 0), float(d in gen.PRIMES),
                  float(d in gen.MOLDURA), counts[j]/max(1, min(200, len(history)))]
    return out


class IndividualAI:
    """25 regressões logísticas regulares, uma por dezena."""
    def __init__(self, epochs=110, lr=0.12, l2=0.05):
        self.epochs, self.lr, self.l2 = epochs, lr, l2
        self.mu = None
        self.sd = None
        self.W = None
        self.b = None

    def fit(self, contests, end=None, min_history=150, stride=4, max_samples=700):
        end = len(contests) if end is None else end
        starts = list(range(min_history, end, max(1, stride)))[-max_samples:]
        if len(starts) < 30:
            raise ValueError('Histórico insuficiente para treinar IA')
        X = np.stack([features(contests, i) for i in starts])
        Y = np.zeros((len(starts), 25), dtype=float)
        for k, i in enumerate(starts):
            Y[k, np.array(contests[i]['dezenas'])-1] = 1.0
        self.mu = X.mean(axis=(0, 1))
        self.sd = X.std(axis=(0, 1))
        self.sd[self.sd < 1e-8] = 1.0
        X = (X-self.mu)/self.sd
        # Um vetor de coeficientes por dezena, mantendo interpretação por posição.
        self.W = np.zeros((25, X.shape[-1]), dtype=float)
        self.b = np.full(25, math.log(0.6/0.4))
        for _ in range(self.epochs):
            z = np.einsum('nkd,kd->nk', X, self.W) + self.b
            p = 1.0/(1.0+np.exp(-np.clip(z, -30, 30)))
            error = p-Y
            grad = np.einsum('nk,nkd->kd', error, X)/len(X) + self.l2*self.W
            self.W -= self.lr*grad
            self.b -= self.lr*error.mean(axis=0)
        return self

    def predict(self, contests):
        X = (features(contests, len(contests))-self.mu)/self.sd
        z = (X*self.W).sum(axis=1)+self.b
        p = 1.0/(1.0+np.exp(-np.clip(z, -30, 30)))
        # Cada concurso contém exatamente 15 dezenas: calibração de soma.
        shift_lo, shift_hi = -15.0, 15.0
        for _ in range(55):
            shift = (shift_lo+shift_hi)/2
            q = 1.0/(1.0+np.exp(-np.clip(z+shift, -30, 30)))
            if q.sum() > 15:
                shift_hi = shift
            else:
                shift_lo = shift
        return 1.0/(1.0+np.exp(-np.clip(z+(shift_lo+shift_hi)/2, -30, 30)))


def hot_cold(contests):
    print('\n🔥❄️ FREQUÊNCIA E ATRASO (descritivos, não preditivos)')
    n = len(contests)
    f = {w: Counter(d for c in contests[-w:] for d in c['dezenas']) for w in WINDOWS}
    gaps = lab.CycleAnalyzer(contests).dezena_gaps()
    ranking = sorted(range(1, 26), key=lambda d: (-f[50][d], d))
    print('Dez | ' + ' '.join(f'{w:>4}' for w in WINDOWS) + ' | Atraso')
    for d in ranking:
        print(f'{d:>3} | ' + ' '.join(f'{f[w][d]:>4}' for w in WINDOWS)
              + f" | {gaps[d]['current_delay']:>6}")
    print('Quentes (50):', ranking[:8], '| Frias (50):', ranking[-8:])
    return f, gaps


def parse_numbers(raw):
    if not raw.strip():
        return []
    numbers = [int(x) for x in raw.replace(',', ' ').replace(';', ' ').split()]
    if len(set(numbers)) != len(numbers) or any(d < 1 or d > 25 for d in numbers):
        raise ValueError('Dezenas devem ser únicas e entre 1 e 25')
    return sorted(numbers)


def ask_int(prompt, default, low=1, high=100000):
    val = input(f'{prompt} [{default}]: ').strip()
    result = int(val) if val else default
    if not low <= result <= high:
        raise ValueError(f'Informe valor entre {low} e {high}')
    return result


def ask_settings():
    n_games = ask_int('Quantidade de jogos', 5, 1, 100)
    n_candidates = ask_int('Tamanho do pool', 5000, n_games, 50000)
    fixed = parse_numbers(input('Fixas (vazio = nenhuma): '))
    semi = parse_numbers(input('Semifixas (vazio = nenhuma): '))
    excluded = parse_numbers(input('Excluídas (vazio = nenhuma): '))
    if set(fixed) & set(excluded):
        raise ValueError('Fixas e excluídas não podem coincidir')
    semi = sorted(set(semi)-set(fixed)-set(excluded))
    if len(fixed) > 15 or 25-len(excluded) < 15:
        raise ValueError('Fixas/excluídas inviabilizam jogos de 15 dezenas')
    min_semi = ask_int('Mínimo de semifixas', 0, 0, len(semi)) if semi else 0
    max_semi = ask_int('Máximo de semifixas', len(semi), min_semi, len(semi)) if semi else 0
    print('Pool: 1=geração solta, 2=universo A, 3=universo B, 4=universo AB')
    source = input('Origem [1]: ').strip() or '1'
    if source not in ('1', '2', '3', '4'):
        raise ValueError('Origem inválida')
    use_criteria = input('Aplicar jogos_criterios.txt? [s/N]: ').strip().lower() == 's'
    use_adaptive = input('Aplicar faixas adaptativas estritas do Lab? [s/N]: ').strip().lower() == 's'
    return dict(n_games=n_games, n_candidates=n_candidates, fixed=fixed,
                semifixed=semi, excluded=excluded, min_semifixed=min_semi,
                max_semifixed=max_semi, source=source,
                use_criteria=use_criteria, use_adaptive=use_adaptive)


def create_pool(contests, cfg, seed=42):
    """Delega geração/filtros ao facilv40; análise adaptativa ao labfacil."""
    if cfg['use_criteria']:
        gen.load_criteria_games('jogos_criterios.txt')
    ranges = {}
    if cfg['use_adaptive']:
        profile = lab.AdaptiveStructuralProfile(contests, window_mode='recent')
        for key in ('pares', 'moldura', 'primos', 'soma', 'amplitude'):
            ranges['range_'+key] = profile.ranges[key]
        print('Faixas adaptativas:', ranges)
    optimizer = gen.PortfolioOptimizer(
        contests, fixed=cfg['fixed'], semifixed=cfg['semifixed'],
        min_semifixed=cfg['min_semifixed'], max_semifixed=cfg['max_semifixed'],
        excluded=cfg['excluded'], use_criteria=cfg['use_criteria'], **ranges)
    if cfg['source'] == '1':
        random.seed(seed)
        pool = optimizer.generate_pool(cfg['n_candidates'])
    else:
        pool = optimizer.generate_universe_pool(
            universe={'2':'A','3':'B','4':'AB'}[cfg['source']],
            max_candidates=cfg['n_candidates'], seed=seed)
    pool = [tuple(sorted(g)) for g in pool]
    pool = list(dict.fromkeys(pool))
    if len(pool) < cfg['n_games']:
        raise RuntimeError(f'Pool insuficiente: {len(pool)} jogos')
    return optimizer, pool


def score_candidates(pool, probs, contests, ai_weight=0.25):
    """IA só pesa se validação prévia autorizar. Score relativo, não probabilidade de 15 pontos."""
    structural = lab.AdaptiveStructuralProfile(contests, window_mode='recent')
    prior = set(contests[-1]['dezenas'])
    # Densidade estrutural e probabilidade individual; ambas normalizadas pelo pool.
    s_ai = np.array([sum(probs[d-1] for d in g)/15 for g in pool])
    s_struct = np.array([-structural.distance(g) for g in pool])
    s_rep = np.array([len(prior.intersection(g)) for g in pool], dtype=float)
    def normalize(a):
        lo, hi = np.percentile(a, [5, 95])
        return np.clip((a-lo)/(hi-lo), 0, 1) if hi > lo else np.full(len(a), 0.5)
    # repetição: sem afirmar previsão, usar somente plausibilidade combinatória.
    repeat_score = np.exp(-0.5*((s_rep-9)/1.25)**2)
    return ai_weight*normalize(s_ai) + (1-ai_weight)*(0.80*normalize(s_struct)+0.20*repeat_score)


def select_portfolio(pool, scores, n_games, shortlist_size=600, seed=42):
    """Shortlist híbrida + Joint real + refinamento condicionado ao score."""
    rng = np.random.default_rng(seed)
    n_top = min(len(pool), max(n_games, shortlist_size))
    best_idx = np.argsort(scores)[-n_top:]
    shortlist = [pool[int(i)] for i in best_idx]
    # Joint calcula cobertura de pares/trincas/exposição na shortlist real.
    joint = gen.JointPortfolioOptimizer(shortlist, n_games, profile=None, seed=seed)
    weights = {'pair': 0.48, 'triple': 0.37, 'exposure': 0.15, 'structure': 0.0}
    selected = [tuple(g) for g in joint.select(weights)]
    # Trocas locais: diversidade Joint e qualidade híbrida; sem duplicatas.
    score_map = dict(zip(pool, scores))
    def objective(p):
        return joint.score_portfolio(p, weights) + 0.08*np.mean([score_map[g] for g in p])
    current = objective(selected)
    for _ in range(2):
        improved = False
        for pos in range(len(selected)):
            for ix in rng.choice(len(shortlist), size=min(65, len(shortlist)), replace=False):
                cand = shortlist[int(ix)]
                if cand in selected and cand != selected[pos]:
                    continue
                trial = selected.copy()
                trial[pos] = cand
                val = objective(trial)
                if val > current+1e-10:
                    selected, current, improved = trial, val, True
        if not improved:
            break
    assert len(set(selected)) == n_games
    return selected


def evaluate(portfolio, draw, prize=None, cost=None):
    """Retorno por concurso; valores padrão são SIMULADOS, não prêmios reais."""
    prize = prize or gen.PREMIO_VALORES
    cost = gen.CUSTO_APOSTA if cost is None else cost
    target = set(draw['dezenas'])
    hits = [len(target.intersection(g)) for g in portfolio]
    income = sum(prize.get(k, 0.0) for k in hits)
    expense = len(portfolio)*cost
    return hits, income, expense


def make_portfolio(contests, cfg, seed=42, ai_weight=0.25, verbose=True):
    optimizer, pool = create_pool(contests, cfg, seed=seed)
    model = IndividualAI().fit(contests, min_history=min(150, max(30, len(contests)//4)))
    probs = model.predict(contests)
    scores = score_candidates(pool, probs, contests, ai_weight=ai_weight)
    portfolio = select_portfolio(pool, scores, cfg['n_games'], seed=seed)
    if verbose:
        print('\n🧠 Ranking de probabilidades do modelo (não calibradas para prever sorteios):')
        print(' '.join(f'{i+1:02d}:{probs[i]:.3f}' for i in np.argsort(-probs)))
        print('\n🎟️ CARTEIRA FINAL')
        for k, g in enumerate(portfolio, 1):
            print(f'{k:02d}: ' + ' '.join(f'{d:02d}' for d in g))
        gen.print_portfolio_metrics(portfolio, 'IAFACIL')
        gen.audit_portfolio(portfolio, applied_criteria=cfg['use_criteria'])
        output = BASE/'iafacil_jogos.csv'
        with output.open('w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f, delimiter=';')
            writer.writerow(['jogo']+[f'D{i:02d}' for i in range(1, 16)])
            for i, g in enumerate(portfolio, 1):
                writer.writerow([i, *g])
        print('📁 Jogos salvos em:', output)
    return portfolio


def backtest(contests, cfg, steps=12, train_min=500, seed=42, ai_weight=0.25):
    """Walk-forward: pool/modelo sempre treinados apenas no passado.

    Baseline usa sorteio aleatório SEM reposição do mesmo pool filtrado.
    Métrica é carteira de 15 dezenas, não Top20.
    """
    if len(contests) < train_min+steps:
        raise ValueError('Histórico insuficiente para os passos solicitados')
    rng = random.Random(seed)
    real_hits, null_hits = [], []
    real_income = null_income = cost_total = 0.0
    results = []
    for idx in range(len(contests)-steps, len(contests)):
        hist = contests[:idx]
        print(f'\n⏳ Walk-forward concurso {contests[idx]["concurso"]} ({idx-(len(contests)-steps)+1}/{steps})')
        opt, pool = create_pool(hist, cfg, seed=seed+idx)
        model = IndividualAI().fit(hist, min_history=min(150, max(30, len(hist)//4)))
        probs = model.predict(hist)
        scores = score_candidates(pool, probs, hist, ai_weight=ai_weight)
        port = select_portfolio(pool, scores, cfg['n_games'], seed=seed+idx)
        null = rng.sample(pool, cfg['n_games'])
        h1, inc1, cost = evaluate(port, contests[idx])
        h0, inc0, _ = evaluate(null, contests[idx])
        real_hits.append(max(h1)); null_hits.append(max(h0))
        real_income += inc1; null_income += inc0; cost_total += cost
        results.append({'concurso':contests[idx]['concurso'], 'melhor_ia':max(h1),
                        'melhor_aleatorio':max(h0), 'premio_ia_simulado':inc1,
                        'premio_aleatorio_simulado':inc0, 'custo_simulado':cost})
        print(f'IA: {max(h1)} | aleatório: {max(h0)} | prêmio simulado IA: R$ {inc1:.2f}')
    delta = np.array(real_hits, dtype=float)-np.array(null_hits, dtype=float)
    roi_real = 100*(real_income/cost_total-1)
    roi_null = 100*(null_income/cost_total-1)
    print('\n📊 WALK-FORWARD — MESMO POOL / MESMO ORÇAMENTO')
    print(f'Melhor acerto médio IA: {np.mean(real_hits):.3f}')
    print(f'Melhor acerto médio aleatório: {np.mean(null_hits):.3f}')
    print(f'Diferença média: {delta.mean():+.3f}')
    print(f'ROI IA SIMULADO: {roi_real:+.2f}% | ROI aleatório SIMULADO: {roi_null:+.2f}%')
    print('⚠️ Um baseline aleatório e poucos concursos não comprovam vantagem estatística.')
    out = BASE/'iafacil_backtest.csv'
    with out.open('w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(results[0]), delimiter=';')
        w.writeheader(); w.writerows(results)
    print('📁 Relatório:', out)
    return results


def placebo(contests, repeats=5, steps=8):
    """Controle negativo temporal com novo treino; sem importar resultados futuros.
    Testa IA individual contra aleatório em conjuntos de 20 dezenas.
    Não substitui backtest da carteira de 15 dezenas.
    """
    if len(contests) < 250+steps:
        raise ValueError('Histórico insuficiente')
    def run(seq, seed):
        model = IndividualAI(epochs=60).fit(seq[:-steps], min_history=150, stride=6, max_samples=400)
        rng = np.random.default_rng(seed)
        diffs = []
        for idx in range(len(seq)-steps, len(seq)):
            # Modelo congelado no começo do bloco: sem fuga do futuro.
            p = model.predict(seq[:idx])
            top20 = set((np.argsort(p)[-20:]+1).tolist())
            random20 = set(rng.choice(np.arange(1, 26), 20, replace=False).tolist())
            actual = set(seq[idx]['dezenas'])
            diffs.append(len(top20 & actual)-len(random20 & actual))
        return float(np.mean(diffs))
    observed = run(contests, 2026)
    rng = np.random.default_rng(91021)
    null = []
    for i in range(repeats):
        seq = list(contests)
        rng.shuffle(seq)
        null.append(run(seq, 1000+i))
    pval = (1+sum(x >= observed for x in null))/(repeats+1)
    print(f'\n🧪 Placebo temporal (Top20, {repeats} embaralhamentos)')
    print(f'Delta real: {observed:+.3f}; delta placebo médio: {np.mean(null):+.3f}')
    print(f'p empírico unilateral: {pval:.4f}')
    print('⚠️ Este teste não valida diretamente o score híbrido nem o ROI.')
    return observed, null, pval


def report(contests):
    hot_cold(contests)
    print('\n📐 RESUMO ESTRUTURAL (Lab v3.2)')
    lab.StructuralAnalyzer(contests).print_report(window=50)
    print('\n📏 LINHAS E COLUNAS (último concurso)')
    print(lab.LineColumnAnalyzer(contests).feats[-1])
    print('\n🔄 CICLOS')
    for k, v in lab.CycleAnalyzer(contests).group_coverage_cycles().items():
        print(f'{k}: ciclos={v["n_cycles"]}, média={v["mean"]}, faltantes={v["missing"]}')


def main():
    print('='*68)
    print(f'🧠 IAFACIL {VERSION} | Gerador v49.9 + Lab v3.2 + IA')
    print('='*68)
    contests = read_contests()
    print(f'Último concurso: {contests[-1]["concurso"]}')
    while True:
        print('\n1. Analisar quentes/frias, atrasos, estrutura, linhas/colunas')
        print('2. Gerar carteira com IA + Joint')
        print('3. Backtest cronológico (carteiras de 15 dezenas)')
        print('4. Placebo temporal (diagnóstico IA Top20)')
        print('5. Ranking de atrasos de trincas/quadras/quinas/senas')
        print('0. Sair')
        choice = input('Escolha: ').strip()
        try:
            if choice == '0':
                break
            elif choice == '1':
                report(contests)
            elif choice == '2':
                cfg = ask_settings()
                weight = float(input('Peso da IA entre 0 e 1 [0.25]: ').strip() or '0.25')
                if not 0 <= weight <= 1:
                    raise ValueError('Peso fora do intervalo')
                print('⚠️ Peso de IA experimental; valide em backtest antes de usar.')
                make_portfolio(contests, cfg, ai_weight=weight)
            elif choice == '3':
                cfg = ask_settings()
                steps = ask_int('Concursos para backtest', 12, 2, 100)
                weight = float(input('Peso IA [0.25]: ').strip() or '0.25')
                if not 0 <= weight <= 1:
                    raise ValueError('Peso inválido')
                backtest(contests, cfg, steps=steps, ai_weight=weight)
            elif choice == '4':
                repeats = ask_int('Embaralhamentos', 5, 2, 100)
                steps = ask_int('Concursos de teste', 8, 2, 100)
                placebo(contests, repeats, steps)
            elif choice == '5':
                k = ask_int('Tamanho da combinação (3 a 6)', 3, 3, 6)
                analyzer = lab.CombinationDelayAnalyzer(contests, k=k)
                lab.print_delay_ranking(analyzer, contests, method='delay', top_n=15, min_count=3)
            else:
                print('Opção inválida')
        except (ValueError, RuntimeError, FileNotFoundError, AssertionError) as exc:
            print('❌', exc)
        except KeyboardInterrupt:
            print('\nOperação interrompida.')
    print('Até a próxima!')


if __name__ == '__main__':
    main()

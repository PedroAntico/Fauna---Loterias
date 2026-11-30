#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
IAFACIL 3.1 — Correções metodológicas sobre v3.0.

CORREÇÕES APLICADAS (feedback v3.0):
  ✅ P1 — Ablation isolado: cada braço roda em DUAS variantes
       (rank_only = top N por score, sem Joint; rank_joint = shortlist + Joint)
       para medir contribuição de cada camada separadamente
  ✅ P2 — Placebo pipeline-level REAL: walk-forward completo com treino
       embaralhado, retreinando e regerando carteira a cada concurso de teste
  ✅ P3 — Bug do random_unfiltered corrigido: hits_all agora guarda
       TODOS os acertos de cada jogo, não só o máximo
  ✅ P4 — Todos os "ROI" renomeados e documentados como ESTIMADO
       (tabela FIXA de prêmios hipotéticos; ROI real exige dados por concurso)
  ✅ P5 — _check_dependencies() no startup verifica todas as interfaces
       reais de facilv40 v49.9 e labfacil v3.2; falha cedo com mensagem clara
  ✅ BONUS — ia_calibration_report(): compara probabilidades previstas com
       frequências observadas, calcula Brier Score e calibração por faixa
  ✅ BONUS — calibrate_weights() otimizado: contexto (pool + modelo) calculado
       1× por passo, reutilizado em todas as opções de ai_weight

DEPENDÊNCIAS (mesma pasta):
  - facilv40.py (v49.9)
  - labfacil.py (v3.2)
  - resultados_lotofacil.csv
  - jogos_criterios.txt (opcional)
  - universoA.csv / universoB.csv (opcional)

AVISO:
  Nenhuma evidência de previsibilidade. Scores são heurísticas.
  Validação cronológica é separada da geração final.
"""

from __future__ import annotations
import csv
import json
import math
import random
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

BASE = Path(__file__).resolve().parent

try:
    import facilv40 as gen
    import labfacil as lab
except ImportError as exc:
    raise SystemExit(
        f"Dependência ausente: {exc}\n"
        f"Coloque facilv40.py e labfacil.py na mesma pasta de iafacil.py")

VERSION = "3.1.0"
WINDOWS = (10, 25, 50, 100, 200)
DECAY = 0.95
DEFAULT_AI_WEIGHT = 0.10


# ============================================================
# 0. VERIFICAÇÃO DE INTERFACES (P5)
# ============================================================
def _check_dependencies():
    """
    Verifica todas as interfaces necessárias antes de rodar.
    Falha cedo com mensagem clara se algo estiver faltando.
    """
    issues = []
    warnings = []

    # facilv40 — críticos
    for attr in ['PortfolioOptimizer', 'JointPortfolioOptimizer',
                 'PREMIO_VALORES', 'CUSTO_APOSTA', 'MOLDURA', 'PRIMES',
                 'print_portfolio_metrics', 'audit_portfolio']:
        if not hasattr(gen, attr):
            issues.append(f"facilv40.{attr}")

    if hasattr(gen, 'PortfolioOptimizer'):
        for meth in ['generate_pool', 'optimize']:
            if not hasattr(gen.PortfolioOptimizer, meth):
                issues.append(f"PortfolioOptimizer.{meth}")
        if not hasattr(gen.PortfolioOptimizer, 'generate_universe_pool'):
            warnings.append(
                "PortfolioOptimizer.generate_universe_pool "
                "(sources 2/3/4 indisponíveis)")

    if hasattr(gen, 'JointPortfolioOptimizer'):
        for meth in ['select', 'score_portfolio']:
            if not hasattr(gen.JointPortfolioOptimizer, meth):
                issues.append(f"JointPortfolioOptimizer.{meth}")

    # labfacil — críticos
    for attr in ['load_all_contests', 'dedupe_contests', 'validate_contests',
                 'CycleAnalyzer', 'StructuralAnalyzer',
                 'CombinationDelayAnalyzer', 'print_delay_ranking']:
        if not hasattr(lab, attr):
            issues.append(f"labfacil.{attr}")

    if not hasattr(lab, 'AdaptiveStructuralProfile'):
        issues.append("labfacil.AdaptiveStructuralProfile")
    elif not hasattr(lab.AdaptiveStructuralProfile, 'distance'):
        issues.append("AdaptiveStructuralProfile.distance")

    if not hasattr(lab, 'LineColumnAnalyzer'):
        warnings.append("labfacil.LineColumnAnalyzer (menu 1 parcial)")

    if issues:
        print("\n❌ INTERFACES CRÍTICAS AUSENTES:")
        for i in issues:
            print(f"   - {i}")
        print("\nAtualize facilv40.py e/ou labfacil.py para versões compatíveis.")
        print("Consulte: v49.9 (facilv40) e v3.2 (labfacil).")
        raise SystemExit(1)

    if warnings:
        print("\n⚠️ Avisos (funcionalidade parcial):")
        for w in warnings:
            print(f"   - {w}")

    print("✅ Interfaces verificadas")


# ============================================================
# 1. I/O E VALIDAÇÃO
# ============================================================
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


def save_config(cfg, path):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)


def load_config(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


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


# ============================================================
# 2. FEATURES
# ============================================================
N_FEATURES = 11


def features_v2(contests, idx):
    """
    Features por dezena usando APENAS contests[:idx] (sem fuga temporal).
    Retorna array (25, 11).
    """
    history = contests[:idx]
    if not history:
        raise ValueError('Empty history')

    counts = {}
    for w in WINDOWS:
        h = history[-w:]
        c = np.zeros(25)
        for cc in h:
            for d in cc['dezenas']:
                c[d-1] += 1
        counts[w] = c / len(h)

    decays = np.zeros(25)
    wsum = 0.0
    for age, cc in enumerate(reversed(history[-100:])):
        w = DECAY ** age
        wsum += w
        for d in cc['dezenas']:
            decays[d-1] += w
    decays /= max(1e-8, wsum)

    gaps = np.zeros(25)
    for d in range(1, 26):
        for age, cc in enumerate(reversed(history)):
            if d in cc['dezenas']:
                gaps[d-1] = age
                break
        else:
            gaps[d-1] = len(history)

    consecutive = np.zeros(25)
    for d in range(1, 26):
        k = 0
        for cc in reversed(history[-10:]):
            if d in cc['dezenas']:
                k += 1
            else:
                break
        consecutive[d-1] = k

    last = set(history[-1]['dezenas'])
    prev = set(history[-2]['dezenas']) if len(history) >= 2 else set()

    feats = np.zeros((25, N_FEATURES))
    for d in range(1, 26):
        j = d - 1
        feats[j, 0] = counts[10][j]
        feats[j, 1] = counts[25][j]
        feats[j, 2] = counts[50][j]
        feats[j, 3] = counts[100][j]
        feats[j, 4] = counts[200][j]
        feats[j, 5] = decays[j]
        feats[j, 6] = min(gaps[j], 50) / 50
        feats[j, 7] = consecutive[j] / 10
        feats[j, 8] = float(d in last)
        feats[j, 9] = float(d in prev)
        feats[j, 10] = counts[50][j] * (1 + decays[j])

    return feats


# ============================================================
# 3. IA INDIVIDUAL
# ============================================================
class IndividualAI:
    """25 regressões logísticas regulares — uma por dezena."""

    def __init__(self, epochs=120, lr=0.10, l2=0.05,
                 val_split=0.15, patience=15, seed=42):
        self.epochs = epochs
        self.lr = lr
        self.l2 = l2
        self.val_split = val_split
        self.patience = patience
        self.seed = seed
        self.mu = None
        self.sd = None
        self.W = None
        self.b = None
        self.history = []

    def fit(self, contests, end=None, min_history=150, stride=4,
            max_samples=700):
        end = len(contests) if end is None else end
        starts = list(range(min_history, end, max(1, stride)))[-max_samples:]
        if len(starts) < 40:
            raise ValueError(
                f'Histórico insuficiente para treinar IA (samples={len(starts)})')

        X = np.stack([features_v2(contests, i) for i in starts])
        Y = np.zeros((len(starts), 25), dtype=float)
        for k, i in enumerate(starts):
            Y[k, np.array(contests[i]['dezenas'])-1] = 1.0

        # Normalização per-(dezena, feature)
        self.mu = X.mean(axis=0)
        self.sd = X.std(axis=0)
        self.sd[self.sd < 1e-8] = 1.0
        Xn = (X - self.mu) / self.sd

        n_val = max(15, int(len(starts) * self.val_split))
        X_tr, X_val = Xn[:-n_val], Xn[-n_val:]
        Y_tr, Y_val = Y[:-n_val], Y[-n_val:]

        self.W = np.zeros((25, N_FEATURES))
        self.b = np.full(25, math.log(0.6/0.4))

        best_val = float('inf')
        best_W = self.W.copy()
        best_b = self.b.copy()
        bad = 0
        self.history = []

        for epoch in range(self.epochs):
            z = np.einsum('nkd,kd->nk', X_tr, self.W) + self.b
            p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
            err = p - Y_tr
            grad = np.einsum('nk,nkd->kd', err, X_tr) / len(X_tr) + self.l2 * self.W
            self.W -= self.lr * grad
            self.b -= self.lr * err.mean(axis=0)

            if (epoch + 1) % 5 == 0:
                zv = np.einsum('nkd,kd->nk', X_val, self.W) + self.b
                pv = 1.0 / (1.0 + np.exp(-np.clip(zv, -30, 30)))
                eps = 1e-9
                loss = float(-np.mean(
                    Y_val * np.log(pv + eps) + (1 - Y_val) * np.log(1 - pv + eps)))
                self.history.append(loss)
                if loss < best_val - 1e-5:
                    best_val = loss
                    best_W = self.W.copy()
                    best_b = self.b.copy()
                    bad = 0
                else:
                    bad += 1
                    if bad >= self.patience:
                        break

        self.W = best_W
        self.b = best_b
        return self

    def predict(self, contests):
        """Probabilidades (25,) somando 15 (calibração de soma)."""
        X = features_v2(contests, len(contests))
        Xn = (X - self.mu) / self.sd
        z = (Xn * self.W).sum(axis=1) + self.b
        lo, hi = -20.0, 20.0
        for _ in range(55):
            mid = (lo + hi) / 2
            q = 1.0 / (1.0 + np.exp(-np.clip(z + mid, -30, 30)))
            if q.sum() > 15:
                hi = mid
            else:
                lo = mid
        return 1.0 / (1.0 + np.exp(-np.clip(z + (lo + hi) / 2, -30, 30)))


# ============================================================
# 4. SCORERS
# ============================================================
def score_frequency(pool, contests):
    freq = np.zeros(25)
    for c in contests[-100:]:
        for d in c['dezenas']:
            freq[d-1] += 1
    freq /= min(100, len(contests))
    return np.array([np.mean([freq[d-1] for d in g]) for g in pool])


def score_delay(pool, contests):
    gaps = np.zeros(25)
    for d in range(1, 26):
        for age, c in enumerate(reversed(contests)):
            if d in c['dezenas']:
                gaps[d-1] = age
                break
        else:
            gaps[d-1] = len(contests)
    gaps_norm = np.minimum(gaps, 50) / 50
    return np.array([np.mean([gaps_norm[d-1] for d in g]) for g in pool])


def score_structural(pool, structural_profile):
    return np.array([-structural_profile.distance(g) for g in pool])


def score_ia_individual(pool, probs):
    return np.array([np.mean([probs[d-1] for d in g]) for g in pool])


def score_ia_aggregate(pool, contests):
    if len(contests) < 20:
        return np.zeros(len(pool))
    recent = contests[-100:]
    pares_cnt = Counter(sum(1 for d in c['dezenas'] if d % 2 == 0) for c in recent)
    mold_cnt = Counter(sum(1 for d in c['dezenas'] if d in gen.MOLDURA) for c in recent)
    prim_cnt = Counter(sum(1 for d in c['dezenas'] if d in gen.PRIMES) for c in recent)
    tgt_pares = pares_cnt.most_common(1)[0][0]
    tgt_mold = mold_cnt.most_common(1)[0][0]
    tgt_prim = prim_cnt.most_common(1)[0][0]

    scores = np.zeros(len(pool))
    for i, g in enumerate(pool):
        p = sum(1 for d in g if d % 2 == 0)
        m = sum(1 for d in g if d in gen.MOLDURA)
        pr = sum(1 for d in g if d in gen.PRIMES)
        scores[i] = -(abs(p - tgt_pares) + abs(m - tgt_mold) + abs(pr - tgt_prim)) / 3.0
    return scores


def normalize(a):
    lo, hi = np.percentile(a, [5, 95])
    if hi <= lo:
        return np.full(len(a), 0.5)
    return np.clip((a - lo) / (hi - lo), 0.0, 1.0)


def score_hybrid(pool, ctx, weights):
    s_ii = normalize(score_ia_individual(pool, ctx['probs']))
    s_ia = normalize(score_ia_aggregate(pool, ctx['contests']))
    s_st = normalize(score_structural(pool, ctx['structural']))
    s_fr = normalize(score_frequency(pool, ctx['contests']))
    s_dl = normalize(score_delay(pool, ctx['contests']))
    return (weights.get('ia_individual', 0.0) * s_ii
            + weights.get('ia_aggregate', 0.0) * s_ia
            + weights.get('structural', 0.0) * s_st
            + weights.get('frequency', 0.0) * s_fr
            + weights.get('delay', 0.0) * s_dl)


# ============================================================
# 5. GERAÇÃO DE POOL
# ============================================================
def ask_settings():
    n_games = ask_int('Quantidade de jogos', 5, 1, 100)
    n_candidates = ask_int('Tamanho do pool', 5000, n_games, 50000)
    fixed = parse_numbers(input('Fixas (vazio = nenhuma): '))
    semi = parse_numbers(input('Semifixas (vazio = nenhuma): '))
    excluded = parse_numbers(input('Excluídas (vazio = nenhuma): '))
    if set(fixed) & set(excluded):
        raise ValueError('Fixas e excluídas não podem coincidir')
    semi = sorted(set(semi) - set(fixed) - set(excluded))
    if len(fixed) > 15 or 25 - len(excluded) < 15:
        raise ValueError('Fixas/excluídas inviabilizam jogos de 15 dezenas')
    min_semi = ask_int('Mínimo de semifixas', 0, 0, len(semi)) if semi else 0
    max_semi = ask_int('Máximo de semifixas', len(semi), min_semi, len(semi)) if semi else 0
    print('Pool: 1=geração solta, 2=universo A, 3=universo B, 4=universo AB')
    source = input('Origem [1]: ').strip() or '1'
    if source not in ('1', '2', '3', '4'):
        raise ValueError('Origem inválida')
    use_criteria = input('Aplicar jogos_criterios.txt? [s/N]: ').strip().lower() == 's'
    use_adaptive = input('Aplicar faixas adaptativas do Lab? [s/N]: ').strip().lower() == 's'
    return dict(
        n_games=n_games, n_candidates=n_candidates,
        fixed=fixed, semifixed=semi, excluded=excluded,
        min_semifixed=min_semi, max_semifixed=max_semi,
        source=source,
        use_criteria=use_criteria, use_adaptive=use_adaptive,
    )


def create_pool(contests, cfg, seed=42):
    if cfg.get('use_criteria'):
        gen.load_criteria_games('jogos_criterios.txt')

    ranges = {}
    if cfg.get('use_adaptive'):
        profile = lab.AdaptiveStructuralProfile(contests, window_mode='recent')
        for key in ('pares', 'moldura', 'primos', 'soma', 'amplitude'):
            ranges['range_' + key] = profile.ranges[key]

    optimizer = gen.PortfolioOptimizer(
        contests,
        fixed=cfg['fixed'], semifixed=cfg['semifixed'],
        min_semifixed=cfg['min_semifixed'], max_semifixed=cfg['max_semifixed'],
        excluded=cfg['excluded'],
        use_criteria=cfg.get('use_criteria', False),
        **ranges)

    if cfg['source'] == '1':
        random.seed(seed)
        pool = optimizer.generate_pool(cfg['n_candidates'])
    else:
        pool = optimizer.generate_universe_pool(
            universe={'2': 'A', '3': 'B', '4': 'AB'}[cfg['source']],
            max_candidates=cfg['n_candidates'],
            seed=seed)

    pool = [tuple(sorted(g)) for g in pool]
    pool = list(dict.fromkeys(pool))
    if len(pool) < cfg['n_games']:
        raise RuntimeError(f'Pool insuficiente: {len(pool)} jogos')
    return optimizer, pool


# ============================================================
# 6. SELEÇÃO DE CARTEIRA (Joint + refinamento)
# ============================================================
def select_portfolio(pool, scores, n_games, shortlist_size=600, seed=42):
    rng = np.random.default_rng(seed)
    n_top = min(len(pool), max(n_games, shortlist_size))
    best_idx = np.argsort(scores)[-n_top:]
    shortlist = [pool[int(i)] for i in best_idx]

    joint = gen.JointPortfolioOptimizer(shortlist, n_games, profile=None, seed=seed)
    weights = {'pair': 0.48, 'triple': 0.37, 'exposure': 0.15, 'structure': 0.0}
    selected = [tuple(g) for g in joint.select(weights)]

    score_map = dict(zip(pool, scores))

    def objective(p):
        return joint.score_portfolio(p, weights) + 0.08 * np.mean([score_map[g] for g in p])

    current = objective(selected)
    for _ in range(2):
        improved = False
        for pos in range(len(selected)):
            for ix in rng.choice(len(shortlist),
                                 size=min(65, len(shortlist)), replace=False):
                cand = shortlist[int(ix)]
                if cand in selected and cand != selected[pos]:
                    continue
                trial = selected.copy()
                trial[pos] = cand
                val = objective(trial)
                if val > current + 1e-10:
                    selected, current, improved = trial, val, True
        if not improved:
            break
    assert len(set(selected)) == n_games
    return selected


def run_arm_rank_only(pool, scores, n_games):
    """Isola o score: top N por score, sem Joint."""
    order = np.argsort(-np.asarray(scores))
    return [pool[int(i)] for i in order[:n_games]]


def run_arm_joint(pool, scores, n_games, seed):
    """Pipeline completo: shortlist híbrida + Joint + refinamento."""
    return select_portfolio(pool, scores, n_games, seed=seed)


# ============================================================
# 7. AVALIAÇÃO
# ============================================================
def evaluate(portfolio, draw, prize=None, cost=None):
    """Retorna (hits_list, income_estimated, expense)."""
    prize = prize or gen.PREMIO_VALORES
    cost = gen.CUSTO_APOSTA if cost is None else cost
    target = set(draw['dezenas'])
    hits = [len(target.intersection(g)) for g in portfolio]
    income = sum(prize.get(k, 0.0) for k in hits)
    expense = len(portfolio) * cost
    return hits, income, expense


# ============================================================
# 8. GERAÇÃO DE CARTEIRA FINAL
# ============================================================
def make_portfolio(contests, cfg, seed=42, ai_weight=DEFAULT_AI_WEIGHT,
                   verbose=True):
    optimizer, pool = create_pool(contests, cfg, seed=seed)
    model = IndividualAI().fit(contests,
                                min_history=min(150, max(30, len(contests)//4)))
    probs = model.predict(contests)
    structural = lab.AdaptiveStructuralProfile(contests, window_mode='recent')

    ctx = {'contests': contests, 'probs': probs, 'structural': structural}
    w = {
        'ia_individual': ai_weight,
        'ia_aggregate': ai_weight * 0.4,
        'structural': 0.4,
        'frequency': 0.2,
        'delay': 0.2,
    }
    wsum = sum(w.values())
    if wsum > 0:
        w = {k: v / wsum for k, v in w.items()}

    scores = score_hybrid(pool, ctx, w)
    portfolio = select_portfolio(pool, scores, cfg['n_games'], seed=seed)

    if verbose:
        print('\n🧠 Ranking de probabilidades (não calibradas para sorteio):')
        order = np.argsort(-probs)
        print(' '.join(f'{i+1:02d}:{probs[i]:.3f}' for i in order))

        print(f'\n⚖️ Pesos híbridos: {w}')
        print('\n🎟️ CARTEIRA FINAL')
        for k, g in enumerate(portfolio, 1):
            print(f'{k:02d}: ' + ' '.join(f'{d:02d}' for d in g))

        gen.print_portfolio_metrics(portfolio, 'IAFACIL')
        gen.audit_portfolio(portfolio, applied_criteria=cfg.get('use_criteria', False))

        output = BASE / 'iafacil_jogos.csv'
        with output.open('w', newline='', encoding='utf-8') as f:
            writer = csv.writer(f, delimiter=';')
            writer.writerow(['jogo'] + [f'D{i:02d}' for i in range(1, 16)])
            for i, g in enumerate(portfolio, 1):
                writer.writerow([i, *g])
        print('📁 Jogos salvos em:', output)

    return portfolio


# ============================================================
# 9. CONTEXTO E ABLATION
# ============================================================
def make_context(contests, cfg, seed=42):
    opt, pool = create_pool(contests, cfg, seed=seed)
    model = IndividualAI().fit(contests,
                                min_history=min(150, max(30, len(contests)//4)))
    probs = model.predict(contests)
    structural = lab.AdaptiveStructuralProfile(contests, window_mode='recent')
    return {
        'pool': pool,
        'probs': probs,
        'contests': contests,
        'structural': structural,
    }


ARM_WEIGHTS = {
    'random':         {'ia_individual': 0.0, 'ia_aggregate': 0.0,
                       'structural': 0.0, 'frequency': 0.0, 'delay': 0.0},
    'frequency':      {'ia_individual': 0.0, 'ia_aggregate': 0.0,
                       'structural': 0.0, 'frequency': 1.0, 'delay': 0.0},
    'delay':          {'ia_individual': 0.0, 'ia_aggregate': 0.0,
                       'structural': 0.0, 'frequency': 0.0, 'delay': 1.0},
    'structural':     {'ia_individual': 0.0, 'ia_aggregate': 0.0,
                       'structural': 1.0, 'frequency': 0.0, 'delay': 0.0},
    'ia_individual':  {'ia_individual': 1.0, 'ia_aggregate': 0.0,
                       'structural': 0.0, 'frequency': 0.0, 'delay': 0.0},
    'ia_aggregate':   {'ia_individual': 0.0, 'ia_aggregate': 1.0,
                       'structural': 0.0, 'frequency': 0.0, 'delay': 0.0},
    'hybrid_full':    {'ia_individual': 0.15, 'ia_aggregate': 0.10,
                       'structural': 0.35, 'frequency': 0.20, 'delay': 0.20},
    'hybrid_no_ia':   {'ia_individual': 0.0, 'ia_aggregate': 0.0,
                       'structural': 0.50, 'frequency': 0.25, 'delay': 0.25},
}


def walk_forward_ablation(contests, cfg, steps=12, seed=42,
                          train_min=500, arms=None, ai_weight=None):
    """
    Ablation walk-forward com DUAS variantes por braço:
      - rank_only: top N por score (sem Joint) → isola o score
      - rank_joint: pipeline completo (shortlist + Joint) → isola o efeito Joint
    """
    if len(contests) < train_min + steps:
        raise ValueError(f'Histórico insuficiente: {len(contests)} < {train_min + steps}')

    arms = arms or [k for k in ARM_WEIGHTS if k != 'random']

    if ai_weight is not None:
        w = ai_weight
        ARM_WEIGHTS['hybrid_full'] = {
            'ia_individual': w,
            'ia_aggregate': w * 0.4,
            'structural': (1 - w) * 0.5,
            'frequency': (1 - w) * 0.25,
            'delay': (1 - w) * 0.25,
        }

    results = {}
    for name in arms + ['random', 'random_unfiltered']:
        results[name] = {
            'rank_only_max': [],
            'rank_joint_max': [],
            'rank_only_hits': [],
            'rank_joint_hits': [],
            'rank_only_premio_estimated': 0.0,
            'rank_joint_premio_estimated': 0.0,
            'custo': 0.0,
            'n': 0,
        }

    for step_i, idx in enumerate(range(len(contests) - steps, len(contests))):
        hist = contests[:idx]
        target = contests[idx]
        concurso_n = target['concurso']
        print(f'\n⏳ [{step_i+1}/{steps}] concurso {concurso_n}')

        ctx = make_context(hist, cfg, seed=seed + idx)
        pool = ctx['pool']
        n_games = cfg['n_games']

        for name in arms:
            weights = ARM_WEIGHTS[name]
            scores = score_hybrid(pool, ctx, weights)
            port_ro = run_arm_rank_only(pool, scores, n_games)
            port_rj = run_arm_joint(pool, scores, n_games, seed=seed + idx)

            h_ro, i_ro, c_ro = evaluate(port_ro, target)
            h_rj, i_rj, _ = evaluate(port_rj, target)

            results[name]['rank_only_max'].append(max(h_ro))
            results[name]['rank_joint_max'].append(max(h_rj))
            results[name]['rank_only_hits'].extend(h_ro)
            results[name]['rank_joint_hits'].extend(h_rj)
            results[name]['rank_only_premio_estimated'] += i_ro
            results[name]['rank_joint_premio_estimated'] += i_rj
            results[name]['custo'] += c_ro
            results[name]['n'] += 1

        # random from pool (baseline pareado)
        rng_l = random.Random(seed + idx)
        port_rand = rng_l.sample(pool, n_games)
        h_r, i_r, c_r = evaluate(port_rand, target)
        results['random']['rank_only_max'].append(max(h_r))
        results['random']['rank_joint_max'].append(max(h_r))
        results['random']['rank_only_hits'].extend(h_r)
        results['random']['rank_joint_hits'].extend(h_r)
        results['random']['rank_only_premio_estimated'] += i_r
        results['random']['rank_joint_premio_estimated'] += i_r
        results['random']['custo'] += c_r
        results['random']['n'] += 1

        # random_unfiltered — CORRIGIDO: guarda TODOS os hits
        rng_u = random.Random(seed + idx + 9999)
        port_unf = [sorted(rng_u.sample(range(1, 26), 15)) for _ in range(n_games)]
        h_u, i_u, c_u = evaluate(port_unf, target)
        results['random_unfiltered']['rank_only_max'].append(max(h_u))
        results['random_unfiltered']['rank_joint_max'].append(max(h_u))
        results['random_unfiltered']['rank_only_hits'].extend(h_u)
        results['random_unfiltered']['rank_joint_hits'].extend(h_u)
        results['random_unfiltered']['rank_only_premio_estimated'] += i_u
        results['random_unfiltered']['rank_joint_premio_estimated'] += i_u
        results['random_unfiltered']['custo'] += c_u
        results['random_unfiltered']['n'] += 1

        print(f'   pool={len(pool)}  arms={len(arms)}')

    print('\n' + '=' * 104)
    print('📊 ABLATION WALK-FORWARD — 2 COLUNAS POR BRAÇO')
    print('   RO = rank_only (top N por score, sem Joint)')
    print('   RJ = rank_joint (shortlist + Joint + refinamento)')
    print('=' * 104)
    print(f'{"braço":<18} | {"RO:max":>8} | {"RJ:max":>8} | {"ΔJ":>7} | '
          f'{"RO:hit/g":>9} | {"RJ:hit/g":>9} | {"RO:ROI*":>8} | {"RJ:ROI*":>8}')
    print('-' * 104)

    summary = {}
    for name in arms + ['random', 'random_unfiltered']:
        r = results[name]
        n = r['n']
        if n == 0:
            continue
        ro_max = float(np.mean(r['rank_only_max']))
        rj_max = float(np.mean(r['rank_joint_max']))
        ro_h = float(np.mean(r['rank_only_hits']))
        rj_h = float(np.mean(r['rank_joint_hits']))
        ro_roi = ((r['rank_only_premio_estimated'] - r['custo']) / r['custo'] * 100
                  if r['custo'] > 0 else 0)
        rj_roi = ((r['rank_joint_premio_estimated'] - r['custo']) / r['custo'] * 100
                  if r['custo'] > 0 else 0)
        summary[name] = {
            'rank_only_max': ro_max, 'rank_joint_max': rj_max,
            'rank_only_hits': ro_h, 'rank_joint_hits': rj_h,
            'rank_only_roi_estimated': ro_roi,
            'rank_joint_roi_estimated': rj_roi,
            'n': n,
        }
        print(f'{name:<18} | {ro_max:>8.3f} | {rj_max:>8.3f} | '
              f'{rj_max - ro_max:>+7.3f} | '
              f'{ro_h:>9.3f} | {rj_h:>9.3f} | '
              f'{ro_roi:>+7.2f}% | {rj_roi:>+7.2f}%')

    print('\n⚠️ ROI* é ESTIMADO com tabela FIXA de prêmios hipotéticos.')
    print('   ROI real exige premiações efetivas por concurso e cotação histórica.')
    print('   ΔJ > 0 significa que o Joint agregou sobre o score puro.')

    print('\n🔬 Comparações pareadas vs random_unfiltered '
          '(H1: braço rank_joint > baseline):')
    base = np.array(results['random_unfiltered']['rank_joint_max'])
    from scipy.stats import ttest_rel
    for name in arms:
        arm = np.array(results[name]['rank_joint_max'])
        if len(arm) < 5:
            continue
        try:
            t, p = ttest_rel(arm, base, alternative='greater')
            sig = '🔍' if p < 0.05 else '  '
            print(f'   {name:<18}: diff={np.mean(arm-base):+.3f} '
                  f't={t:+.2f} p={p:.4f} {sig}')
        except Exception as e:
            print(f'   {name}: erro — {e}')

    print('\n🔬 Comparações pareadas RO vs RJ (H1: RJ > RO dentro do braço):')
    for name in arms:
        ro = np.array(results[name]['rank_only_max'])
        rj = np.array(results[name]['rank_joint_max'])
        if len(ro) < 5:
            continue
        try:
            t, p = ttest_rel(rj, ro, alternative='greater')
            sig = '🔍' if p < 0.05 else '  '
            print(f'   {name:<18}: ΔJ={np.mean(rj-ro):+.3f} '
                  f't={t:+.2f} p={p:.4f} {sig}')
        except Exception as e:
            print(f'   {name}: erro — {e}')

    print('\n⚠️ n≤30 é DIAGNÓSTICO. Evidência exige p<0.05 em múltiplas janelas.')

    out = BASE / 'iafacil_ablation.csv'
    with out.open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f, delimiter=';')
        w.writerow(['arm', 'rank_only_max', 'rank_joint_max',
                    'rank_only_hits', 'rank_joint_hits',
                    'rank_only_roi_estimated', 'rank_joint_roi_estimated', 'n'])
        for name, s in summary.items():
            w.writerow([name, round(s['rank_only_max'], 4),
                        round(s['rank_joint_max'], 4),
                        round(s['rank_only_hits'], 4),
                        round(s['rank_joint_hits'], 4),
                        round(s['rank_only_roi_estimated'], 2),
                        round(s['rank_joint_roi_estimated'], 2),
                        s['n']])
    print(f'\n📁 Salvo: {out}')
    return {'summary': summary, 'raw': results}


# ============================================================
# 10. CALIBRAÇÃO (otimizada: contexto 1× por passo)
# ============================================================
def calibrate_weights(contests, cfg, val_steps=20, seed=42,
                      ia_weight_options=(0.0, 0.05, 0.10, 0.20, 0.30)):
    """Escolhe ai_weight na validação. Contexto calculado 1× por passo."""
    if len(contests) < val_steps + 300:
        raise ValueError(f'Histórico insuficiente: {len(contests)} < {val_steps+300}')
    val_start = len(contests) - val_steps
    train = contests[:val_start]
    val = contests[val_start:]

    print(f'\n🔧 Calibração | treino={len(train)} val={len(val)}')
    results = {w: {'sum_max': 0, 'n': 0} for w in ia_weight_options}
    t0 = time.time()

    for i, draw in enumerate(val):
        hist = train + val[:i]
        ctx = make_context(hist, cfg, seed=seed + i)

        for w_ia in ia_weight_options:
            weights = {
                'ia_individual': w_ia,
                'ia_aggregate': w_ia * 0.4,
                'structural': (1 - w_ia) * 0.5,
                'frequency': (1 - w_ia) * 0.25,
                'delay': (1 - w_ia) * 0.25,
            }
            scores = score_hybrid(ctx['pool'], ctx, weights)
            port = select_portfolio(ctx['pool'], scores, cfg['n_games'], seed=seed + i)
            h, _, _ = evaluate(port, draw)
            results[w_ia]['sum_max'] += max(h)
            results[w_ia]['n'] += 1

        if (i + 1) % 5 == 0:
            print(f'   [{i+1}/{len(val)}] {time.time()-t0:.0f}s')

    print(f'\n{"ai_weight":>10} | {"mean_max_hits":>13}')
    for w, r in results.items():
        print(f'   {w:>8.2f} | {r["sum_max"]/max(1, r["n"]):>13.3f}')

    best_w = max(results, key=lambda w: results[w]['sum_max'])
    print(f'\n✅ Melhor ai_weight na validação: {best_w:.2f}')
    print('   Use este valor no teste — nunca no mesmo período de validação.')
    return best_w, {w: r['sum_max']/max(1, r['n']) for w, r in results.items()}


# ============================================================
# 11. PLACEBO PIPELINE-LEVEL COMPLETO (P2)
# ============================================================
def placebo_pipeline(contests, cfg, steps=5, repeats=3, seed=42,
                     ai_weight=DEFAULT_AI_WEIGHT, placebo_n_candidates=None):
    """
    Placebo pipeline-level com walk-forward completo.
    Para CADA embaralhamento:
      1. Embaralha o histórico de treino.
      2. Para cada i no teste: hist = shuffle(treino) + teste[:i]
      3. Regera pool, modelo e carteira.
      4. Avalia no concurso real de teste i.
      5. Calcula delta = hits(carteira) - hits(aleatória_do_pool).
    """
    if len(contests) < 300 + steps:
        raise ValueError('Histórico insuficiente para placebo')

    train_end = len(contests) - steps
    train_real = contests[:train_end]
    real_test = contests[train_end:]

    cfg_placebo = dict(cfg)
    if placebo_n_candidates is not None:
        cfg_placebo['n_candidates'] = min(placebo_n_candidates,
                                          cfg.get('n_candidates', 5000))

    weights = {
        'ia_individual': ai_weight,
        'ia_aggregate': ai_weight * 0.4,
        'structural': 0.4,
        'frequency': 0.2,
        'delay': 0.2,
    }
    wsum = sum(weights.values())
    if wsum > 0:
        weights = {k: v / wsum for k, v in weights.items()}

    def run_walk_forward(train_seq, seed_base):
        deltas = []
        hits_list = []
        for i, draw in enumerate(real_test):
            hist = train_seq + real_test[:i]
            try:
                ctx = make_context(hist, cfg_placebo, seed=seed_base + i)
                scores = score_hybrid(ctx['pool'], ctx, weights)
                port = select_portfolio(ctx['pool'], scores,
                                        cfg['n_games'], seed=seed_base + i)
            except Exception as e:
                print(f'   ⚠️ pipeline falhou em i={i}: {e}')
                deltas.append(0.0)
                hits_list.append(0)
                continue

            rng_l = random.Random(seed_base + i + 5000)
            rand_port = rng_l.sample(ctx['pool'], cfg['n_games'])

            h_real = max(len(set(draw['dezenas']) & set(g)) for g in port)
            h_rand = max(len(set(draw['dezenas']) & set(g)) for g in rand_port)
            deltas.append(h_real - h_rand)
            hits_list.append(h_real)
        return float(np.mean(deltas)) if deltas else 0.0, hits_list

    print('\n🧪 Placebo pipeline-level com walk-forward completo')
    print(f'   steps={steps} | repeats={repeats} | '
          f'pool_placebo={cfg_placebo.get("n_candidates", "?")}')

    print('\n   Rodada REAL...')
    t0 = time.time()
    real_delta, real_hits = run_walk_forward(train_real, seed)
    print(f'   delta real = {real_delta:+.4f}  '
          f'(mean_max_hits={np.mean(real_hits):.3f})  '
          f'[{time.time()-t0:.0f}s]')

    print(f'\n   Rodadas PLACEBO ({repeats} embaralhamentos)...')
    rng = np.random.default_rng(seed + 100)
    placebo_deltas = []
    for rep in range(repeats):
        perm = list(range(train_end))
        rng.shuffle(perm)
        shuffled_train = [train_real[j] for j in perm]
        t_rep = time.time()
        d, _ = run_walk_forward(shuffled_train, seed + rep + 1)
        placebo_deltas.append(d)
        print(f'   [{rep+1}/{repeats}] delta_placebo={d:+.4f}  '
              f'[{time.time()-t_rep:.0f}s]')

    placebo_arr = np.array([d for d in placebo_deltas if not math.isnan(d)])
    if len(placebo_arr) == 0:
        print('\n⚠️ Todos os placebos falharam.')
        return None

    pval = (1 + int(np.sum(placebo_arr >= real_delta))) / (len(placebo_arr) + 1)

    print(f'\n📊 Resultado placebo pipeline-level:')
    print(f'   Delta real:             {real_delta:+.4f}')
    print(f'   Delta placebo (n={len(placebo_arr)}): μ={placebo_arr.mean():+.4f} '
          f'σ={placebo_arr.std():.4f}')
    print(f'   p empírico unilateral:   {pval:.4f}')
    print('\n   ⚠️ Este teste avalia o PIPELINE completo (pool + modelo + '
          'Joint + seleção).')
    print('      p>0.05 aqui significa: pipeline NÃO bate o embaralhamento.')
    print('      p<0.05 em n pequeno pode ser ruído — repita em várias janelas.')

    return {
        'real_delta': real_delta,
        'placebo_mean': float(placebo_arr.mean()),
        'placebo_std': float(placebo_arr.std()),
        'placebo_deltas': placebo_deltas,
        'p_value': float(pval),
        'repeats': len(placebo_arr),
        'steps': steps,
    }


# ============================================================
# 12. CALIBRAÇÃO DO IA INDIVIDUAL (BONUS)
# ============================================================
def ia_calibration_report(contests, n_samples=200, train_min=500, seed=42):
    """
    Compara probabilidades previstas com frequências observadas.
    Reporta Brier Score e calibração por faixa de probabilidade.
    """
    if len(contests) < train_min + n_samples:
        print(f'⚠️ Insuficiente: {len(contests)} < {train_min + n_samples}')
        return None

    train_end = len(contests) - n_samples
    print(f'\n📊 Calibração IA | treino={train_end} | teste={n_samples}')

    try:
        model = IndividualAI(seed=seed).fit(contests[:train_end])
    except Exception as e:
        print(f'❌ Modelo falhou: {e}')
        return None

    all_p = []
    all_a = []
    preds_by_dez = [[] for _ in range(25)]
    acts_by_dez = [[] for _ in range(25)]

    for i in range(train_end, len(contests)):
        probs = model.predict(contests[:i])
        actual = set(contests[i]['dezenas'])
        for d in range(1, 26):
            p = probs[d-1]
            a = 1 if d in actual else 0
            all_p.append(p)
            all_a.append(a)
            preds_by_dez[d-1].append(p)
            acts_by_dez[d-1].append(a)

    all_p = np.array(all_p)
    all_a = np.array(all_a)
    brier = float(np.mean((all_p - all_a) ** 2))

    print(f'\n📈 Brier Score: {brier:.4f}  '
          f'(0=perfeito, 0.25=random, >0.25=pior que random)')

    if brier > 0.24:
        print('   ⚠️ Próximo de random: IA individual não está discriminando bem.')
    elif brier > 0.20:
        print('   📊 Ligeiramente abaixo de random: possível sinal fraco.')
    else:
        print('   🔍 Bem abaixo de random: investigar (pode ser overfit).')

    print(f'\n📊 Calibração por faixa de probabilidade:')
    print(f'   {"faixa":>12} | {"n":>6} | {"pred_μ":>8} | {"obs_μ":>8} | {"erro":>+8}')
    bins = [(0.0, 0.4), (0.4, 0.5), (0.5, 0.6), (0.6, 0.7), (0.7, 1.0)]
    for lo, hi in bins:
        mask = (all_p >= lo) & (all_p < hi)
        n = int(mask.sum())
        if n == 0:
            continue
        pred_m = float(all_p[mask].mean())
        obs_m = float(all_a[mask].mean())
        print(f'   [{lo:.1f},{hi:.1f})  | {n:>6} | {pred_m:>8.4f} | '
              f'{obs_m:>8.4f} | {pred_m-obs_m:>+8.4f}')

    print(f'\n📊 Top 5 dezenas com MAIOR erro de calibração:')
    errors = []
    for d in range(1, 26):
        mp = float(np.mean(preds_by_dez[d-1]))
        of = float(np.mean(acts_by_dez[d-1]))
        errors.append((abs(mp - of), d, mp, of))
    errors.sort(reverse=True)
    for err, d, mp, of in errors[:5]:
        print(f'   {d:02d}: previsto={mp:.4f} obs={of:.4f} erro={mp-of:+.4f}')

    print('\n⚠️ Calibração NÃO prova capacidade preditiva.')
    print('   Mesmo probabilidades bem calibradas podem ser reflexo de '
          'frequências marginais estáveis, não de sinal temporal.')

    return {
        'brier': brier, 'n': n_samples,
        'all_p': all_p, 'all_a': all_a,
    }


# ============================================================
# 13. RELATÓRIO DESCRITIVO
# ============================================================
def hot_cold(contests):
    print('\n🔥❄️ FREQUÊNCIA E ATRASO (descritivos, não preditivos)')
    f = {w: Counter(d for c in contests[-w:] for d in c['dezenas'])
         for w in WINDOWS}
    gaps = lab.CycleAnalyzer(contests).dezena_gaps()
    ranking = sorted(range(1, 26), key=lambda d: (-f[50][d], d))
    print('Dez | ' + ' '.join(f'{w:>4}' for w in WINDOWS) + ' | Atraso')
    for d in ranking:
        print(f'{d:>3} | ' + ' '.join(f'{f[w][d]:>4}' for w in WINDOWS)
              + f" | {gaps[d]['current_delay']:>6}")
    print('Quentes (50):', ranking[:8])
    print('Frias (50):', ranking[-8:])
    return f, gaps


def report(contests):
    hot_cold(contests)
    print('\n📐 RESUMO ESTRUTURAL (Lab v3.2)')
    lab.StructuralAnalyzer(contests).print_report(window=50)
    print('\n📏 LINHAS E COLUNAS (último concurso)')
    print(lab.LineColumnAnalyzer(contests).feats[-1])
    print('\n🔄 CICLOS')
    for k, v in lab.CycleAnalyzer(contests).group_coverage_cycles().items():
        print(f'{k}: ciclos={v["n_cycles"]}, '
              f'média={v["mean"]}, faltantes={v["missing"]}')


# ============================================================
# 14. MENU
# ============================================================
def main():
    print('=' * 72)
    print(f'🧠 IAFACIL {VERSION} | Gerador v49.9 + Lab v3.2 + IA (v3.1)')
    print('=' * 72)
    print('⚠️  Nenhuma evidência de previsibilidade. Scores são heurísticas.')
    print('    Validação cronológica é separada da geração final.')

    _check_dependencies()

    contests = read_contests()
    print(f'Último concurso: {contests[-1]["concurso"]}')

    while True:
        print('\n1. Analisar quentes/frias, atrasos, estrutura, 5×5')
        print('2. Gerar carteira (IA + Joint + refinamento)')
        print('3. ABLATION walk-forward (RO/RJ por braço, isola componentes)')
        print('4. Placebo pipeline-level (walk-forward completo)')
        print('5. Calibrar ai_weight (validação, sem teste)')
        print('6. Calibração da IA (Brier, faixas, erros por dezena)')
        print('7. Ranking de atrasos k=3..6')
        print('8. Salvar/carregar config')
        print('0. Sair')
        choice = input('Escolha: ').strip()

        try:
            if choice == '0':
                break

            elif choice == '1':
                report(contests)

            elif choice == '2':
                cfg = ask_settings()
                w = input(f'Peso IA [0-1, default {DEFAULT_AI_WEIGHT}]: ').strip()
                weight = float(w) if w else DEFAULT_AI_WEIGHT
                if not 0 <= weight <= 1:
                    raise ValueError('Peso fora do intervalo')
                make_portfolio(contests, cfg, ai_weight=weight)

            elif choice == '3':
                cfg = ask_settings()
                steps = ask_int('Concursos no walk-forward', 12, 2, 100)
                w = input(f'Peso IA para híbridos '
                          f'[default {DEFAULT_AI_WEIGHT}]: ').strip()
                weight = float(w) if w else DEFAULT_AI_WEIGHT
                walk_forward_ablation(contests, cfg, steps=steps,
                                      ai_weight=weight)

            elif choice == '4':
                cfg = ask_settings()
                steps = ask_int('Concursos no placebo', 5, 2, 50)
                repeats = ask_int('Embaralhamentos', 3, 2, 30)
                w = input(f'Peso IA [default {DEFAULT_AI_WEIGHT}]: ').strip()
                weight = float(w) if w else DEFAULT_AI_WEIGHT
                placebo_pipeline(contests, cfg, steps=steps,
                                 repeats=repeats, ai_weight=weight,
                                 placebo_n_candidates=2000)

            elif choice == '5':
                cfg = ask_settings()
                val_steps = ask_int('Concursos de validação', 20, 5, 200)
                calibrate_weights(contests, cfg, val_steps=val_steps)

            elif choice == '6':
                n_samples = ask_int('Concursos para calibrar IA', 200, 50, 500)
                ia_calibration_report(contests, n_samples=n_samples)

            elif choice == '7':
                k = ask_int('Tamanho da combinação (3 a 6)', 3, 3, 6)
                analyzer = lab.CombinationDelayAnalyzer(contests, k=k)
                lab.print_delay_ranking(analyzer, contests,
                                         method='delay', top_n=15, min_count=3)

            elif choice == '8':
                action = input('[s]alvar / [c]arregar / [ENTER] cancelar: ').strip().lower()
                path = input('Caminho [iafacil_config.json]: ').strip() or 'iafacil_config.json'
                path = BASE / path
                if action == 's':
                    cfg = ask_settings()
                    save_config(cfg, path)
                    print(f'💾 Salvo em {path}')
                elif action == 'c':
                    cfg = load_config(path)
                    print('Config carregado:')
                    for k, v in cfg.items():
                        print(f'   {k} = {v}')
                else:
                    print('Cancelado.')

            else:
                print('Opção inválida')

        except (ValueError, RuntimeError, FileNotFoundError,
                AssertionError) as exc:
            print('❌', exc)
        except KeyboardInterrupt:
            print('\nOperação interrompida.')
            break

    print('Até a próxima!')


if __name__ == '__main__':
    main()

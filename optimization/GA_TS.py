import numpy as np
import random
import time
import copy
from collections import deque
from utils import initialize_population, single_function



def selection(population, fitnesses):
    # (与GA代码相同)
    parents = []
    for _ in range(len(population)):
        indices = random.sample(range(len(population)), 3)
        best_idx = min(indices, key=lambda i: fitnesses[i])
        parents.append(population[best_idx])
    return parents


def crossover(p1, p2, jobs_num):
    # (与GA代码相同)
    job_set = set(random.sample(range(jobs_num), random.randint(1, jobs_num - 1)))
    c1_os = [g for g in p1['os'] if g in job_set] + [g for g in p2['os'] if g not in job_set]
    c2_os = [g for g in p2['os'] if g in job_set] + [g for g in p1['os'] if g not in job_set]
    cut1, cut2 = sorted(random.sample(range(len(p1['ma'])), 2))
    c1_ma = p1['ma'][:cut1] + p2['ma'][cut1:cut2] + p1['ma'][cut2:]
    c2_ma = p2['ma'][:cut1] + p1['ma'][cut1:cut2] + p2['ma'][cut2:]
    return {'os': c1_os, 'ma': c1_ma}, {'os': c2_os, 'ma': c2_ma}


def mutation(ind, jobs_data):
    # (与GA代码相同)
    mutant = copy.deepcopy(ind)
    if random.random() < 0.5: i, j = random.sample(range(len(mutant['os'])), 2); mutant['os'][i], mutant['os'][j] = \
    mutant['os'][j], mutant['os'][i]
    if random.random() < 0.5:
        ops_per_job = [len(job) for job in jobs_data];
        ma_idx = random.randint(0, len(mutant['ma']) - 1);
        total_ops = 0
        for j_idx, count in enumerate(ops_per_job):
            if total_ops + count > ma_idx:
                op_idx = ma_idx - total_ops
                if len(jobs_data[j_idx][op_idx]) > 1: mutant['ma'][ma_idx] = random.randint(0, len(
                    jobs_data[j_idx][op_idx]) - 1)
                break
            total_ops += count
    return mutant


def get_neighborhood(solution, jobs_data, size):
    # (与TS代码相同)
    neighborhood = [];
    ops_per_job = [len(job) for job in jobs_data]
    for _ in range(size):
        neighbor = copy.deepcopy(solution)
        move = None
        if random.random() < 0.5:
            i, j = random.sample(range(len(solution['os'])), 2)
            neighbor['os'][i], neighbor['os'][j] = neighbor['os'][j], neighbor['os'][i]
            move = ('os', min(i, j), max(i, j))
        else:
            ma_idx = random.randint(0, len(solution['ma']) - 1)
            total_ops = 0
            for j_idx, count in enumerate(ops_per_job):
                if total_ops + count > ma_idx:
                    op_idx = ma_idx - total_ops
                    if len(jobs_data[j_idx][op_idx]) > 1:
                        new_choice = random.randint(0, len(jobs_data[j_idx][op_idx]) - 1)
                        if new_choice != neighbor['ma'][ma_idx]: neighbor['ma'][ma_idx] = new_choice; move = ('ma',
                                                                                                              ma_idx,
                                                                                                              new_choice)
                    break
                total_ops += count
        if move: neighborhood.append((neighbor, move))
    return neighborhood


def local_search_with_tabu(individual, jobs_num, machines_num, jobs_data, max_iter, tabu_tenure, function):
    # (与GA-TS代码相同)
    current_sol = individual
    best_sol_local = current_sol
    best_fit_local = single_function(best_sol_local, jobs_num, machines_num, jobs_data, function)
    tabu_list = deque(maxlen=tabu_tenure)
    for _ in range(max_iter):
        neighborhood = get_neighborhood(current_sol, jobs_data, size=10)
        best_neighbor, best_neighbor_fit, best_move = None, float('inf'), None
        for neighbor, move in neighborhood:
            fit = single_function(neighbor, jobs_num, machines_num, jobs_data, function)
            if move not in tabu_list:
                if fit < best_neighbor_fit: best_neighbor, best_neighbor_fit, best_move = neighbor, fit, move
            elif fit < best_fit_local:
                best_neighbor, best_neighbor_fit, best_move = neighbor, fit, move; break
        if best_neighbor:
            current_sol = best_neighbor;
            tabu_list.append(best_move)
            if best_neighbor_fit < best_fit_local: best_sol_local, best_fit_local = current_sol, best_neighbor_fit
    return best_sol_local


# ===================================================================
# 模块 4: GA-TS 主执行函数
# ===================================================================
def run_ga_ts_hybrid(jobs_num, machines_num, jobs_data, strategy_rate: list, generations: int,
                     function: str, cx_rate=0.8, ls_rate=0.2, ls_iter=15, ls_tenure=5, show_progress=True):
    """
    执行一次完整的混合GA-TS算法。
    返回: 最优解，最优适应度，以及收敛过程数据。
    """
    population = initialize_population(jobs_num, machines_num, jobs_data, strategy_rate)
    best_sol_global, best_fit_global = None, float('inf')
    convergence_curve = []
    pop_size = sum(strategy_rate)

    for gen in range(generations):
        fitnesses = [single_function(ind, jobs_num, machines_num, jobs_data, function) for ind in population]

        current_best_fit = min(fitnesses)
        if current_best_fit < best_fit_global:
            best_fit_global = current_best_fit
            best_sol_global = population[fitnesses.index(best_fit_global)]

        convergence_curve.append(best_fit_global)

        if show_progress and (gen + 1) % 10 == 0:
            print(f"  Gen {gen + 1:3d}/{generations} | Best Makespan: {best_fit_global:.2f}")

        parents = selection(population, fitnesses)
        next_gen = [copy.deepcopy(best_sol_global)]

        while len(next_gen) < pop_size:
            p1, p2 = random.sample(parents, 2)
            c1, c2 = crossover(p1, p2, jobs_num) if random.random() < cx_rate else (p1, p2)
            c1, c2 = mutation(c1, jobs_data), mutation(c2, jobs_data)

            if random.random() < ls_rate:
                c1 = local_search_with_tabu(c1, jobs_num, machines_num, jobs_data, max_iter=ls_iter,
                                            tabu_tenure=ls_tenure, function=function)
            if random.random() < ls_rate:
                c2 = local_search_with_tabu(c2, jobs_num, machines_num, jobs_data, max_iter=ls_iter,
                                            tabu_tenure=ls_tenure, function=function)

            next_gen.append(c1)
            if len(next_gen) < pop_size:
                next_gen.append(c2)

        population = next_gen

    return best_sol_global, best_fit_global, convergence_curve

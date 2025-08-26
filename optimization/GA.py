import random
import copy
from utils import initialize_population, single_function


def selection(population: list, fitness: list) -> list:
    """锦标赛选择"""
    parents = []
    for _ in range(len(population)):
        indices = random.sample(range(len(population)), 3)
        best_idx = min(indices, key=lambda i: fitness[i])
        parents.append(population[best_idx])
    return parents


def crossover(p1: dict, p2: dict, jobs_num: int):
    """交叉"""
    job_set = set(random.sample(range(jobs_num), random.randint(1, jobs_num - 1)))
    c1_os = [g for g in p1['os'] if g in job_set] + [g for g in p2['os'] if g not in job_set]
    c2_os = [g for g in p2['os'] if g in job_set] + [g for g in p1['os'] if g not in job_set]
    cut1, cut2 = sorted(random.sample(range(len(p1['ma'])), 2))
    c1_ma = p1['ma'][:cut1] + p2['ma'][cut1:cut2] + p1['ma'][cut2:]
    c2_ma = p2['ma'][:cut1] + p1['ma'][cut1:cut2] + p2['ma'][cut2:]
    return {'os': c1_os, 'ma': c1_ma}, {'os': c2_os, 'ma': c2_ma}


def mutation(ind: dict, jobs_data: list):
    """变异"""
    mutant = copy.deepcopy(ind)
    if random.random() < 0.5: i, j = random.sample(range(len(mutant['os'])), 2); mutant['os'][i], mutant['os'][j] = \
    mutant['os'][j], mutant['os'][i]
    if random.random() < 0.5:
        ops_per_job = [len(job) for job in jobs_data]
        ma_idx = random.randint(0, len(mutant['ma']) - 1)
        total_ops = 0
        for j_idx, count in enumerate(ops_per_job):
            if total_ops + count > ma_idx:
                op_idx = ma_idx - total_ops
                if len(jobs_data[j_idx][op_idx]) > 1: mutant['ma'][ma_idx] = random.randint(0, len(
                    jobs_data[j_idx][op_idx]) - 1)
                break
            total_ops += count
    return mutant


def run_genetic_algorithm(jobs_num: int, machines_num: int, jobs_data: list, strategy_rate: list,
                          generations: int, function: str, cx_rate: float=0.8, show_progress=True):
    """执行一次完整的遗传算法,返回最优解，最优适应度，以及收敛过程数据。"""
    population = initialize_population(jobs_num, machines_num, jobs_data, strategy_rate)
    best_sol_ever = None
    best_fit_ever = float('inf')
    convergence_curve = []
    pop_size = sum(strategy_rate)

    for gen in range(generations):
        fitnesses = [single_function(ind, jobs_num, machines_num, jobs_data, function) for ind in population]

        current_best_fit = min(fitnesses)
        if current_best_fit < best_fit_ever:
            best_fit_ever = current_best_fit
            best_sol_ever = population[fitnesses.index(best_fit_ever)]

        convergence_curve.append(best_fit_ever)  # 记录每一代的历史最优值

        if show_progress and (gen + 1) % 10 == 0:
            print(f"  Gen {gen + 1:3d}/{generations} | Best Makespan: {best_fit_ever:.2f}")

        parents = selection(population, fitnesses)
        next_gen = [copy.deepcopy(best_sol_ever)]

        while len(next_gen) < pop_size:
            p1, p2 = random.sample(parents, 2)
            c1, c2 = crossover(p1, p2, jobs_num) if random.random() < cx_rate else (p1, p2)
            next_gen.append(mutation(c1, jobs_data))
            if len(next_gen) < pop_size:
                next_gen.append(mutation(c2, jobs_data))

        population = next_gen

    return best_sol_ever, best_fit_ever, convergence_curve

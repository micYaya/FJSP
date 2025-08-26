import numpy as np
import random
import copy
from utils import initialize_population, single_function


def generate_random_solution(jobs_num, jobs_data):
    """生成一个随机蜜源（解）"""
    operations_num = [len(job) for job in jobs_data]
    os_part = [i for i, num in enumerate(operations_num) for _ in range(num)]
    random.shuffle(os_part)
    ma_part = [random.randint(0, len(jobs_data[j][o]) - 1) for j in range(jobs_num) for o in range(operations_num[j])]
    return {'os': os_part, 'ma': ma_part}


def generate_neighbor_solution(solution, jobs_data):
    """在给定蜜源的邻域内寻找一个新的蜜源。"""
    neighbor = copy.deepcopy(solution)
    if random.random() < 0.5:
        idx1, idx2 = random.sample(range(len(neighbor['os'])), 2)
        neighbor['os'][idx1], neighbor['os'][idx2] = neighbor['os'][idx2], neighbor['os'][idx1]
    else:
        ops_per_job = [len(job) for job in jobs_data]
        ma_idx = random.randint(0, len(neighbor['ma']) - 1)
        total_ops = 0
        job_idx, op_idx = -1, -1
        for i, count in enumerate(ops_per_job):
            if total_ops + count > ma_idx:
                job_idx, op_idx = i, ma_idx - total_ops
                break
            total_ops += count
        if job_idx != -1 and len(jobs_data[job_idx][op_idx]) > 1:
            original_choice = neighbor['ma'][ma_idx]
            new_choice = random.randint(0, len(jobs_data[job_idx][op_idx]) - 1)
            while new_choice == original_choice:
                new_choice = random.randint(0, len(jobs_data[job_idx][op_idx]) - 1)
            neighbor['ma'][ma_idx] = new_choice
    return neighbor

# ===================================================================
# 模块 4: ABC 主执行函数
# ===================================================================
def run_abc_algorithm(jobs_num: int, machines_num: int, jobs_data: list, strategy_rate: list,
                          max_iter: int, function: str, limit=20, show_progress=True):
    """
    执行一次完整的人工蜂群算法。
    返回: 最优解，最优适应度，以及收敛过程数据。
    """
    food_sources = initialize_population(jobs_num, machines_num, jobs_data, strategy_rate)
    pop_size = sum(strategy_rate)
    fitnesses = [single_function(sol, jobs_num, machines_num, jobs_data, function) for sol in food_sources]
    trials = [0] * pop_size

    best_fitness = min(fitnesses)
    best_solution = food_sources[fitnesses.index(best_fitness)]
    convergence_curve = []

    for i in range(max_iter):
        # Employed Bee Phase
        for j in range(pop_size):
            neighbor = generate_neighbor_solution(food_sources[j], jobs_data)
            neighbor_fit = single_function(neighbor, jobs_num, machines_num, jobs_data, function)
            if neighbor_fit < fitnesses[j]:
                food_sources[j], fitnesses[j], trials[j] = neighbor, neighbor_fit, 0
            else:
                trials[j] += 1

        # Onlooker Bee Phase
        qualities = [1 / (1 + f) for f in fitnesses]
        total_quality = sum(qualities)
        if total_quality == 0: continue  # Avoid division by zero if all qualities are 0
        probabilities = [q / total_quality for q in qualities]

        for _ in range(pop_size):
            chosen_idx = np.random.choice(range(pop_size), p=probabilities)
            neighbor = generate_neighbor_solution(food_sources[chosen_idx], jobs_data)
            neighbor_fit = single_function(neighbor, jobs_num, machines_num, jobs_data, function)
            if neighbor_fit < fitnesses[chosen_idx]:
                food_sources[chosen_idx], fitnesses[chosen_idx], trials[chosen_idx] = neighbor, neighbor_fit, 0
            else:
                trials[chosen_idx] += 1

        # Scout Bee Phase
        for j in range(pop_size):
            if trials[j] > limit:
                food_sources[j] = generate_random_solution(jobs_num, jobs_data)
                fitnesses[j] = single_function(food_sources[j], jobs_num, machines_num, jobs_data, function)
                trials[j] = 0

        current_best_fitness = min(fitnesses)
        if current_best_fitness < best_fitness:
            best_fitness = current_best_fitness
            best_solution = food_sources[fitnesses.index(best_fitness)]

        convergence_curve.append(best_fitness)  # 记录每次迭代后的历史最优值

        if show_progress and (i + 1) % 10 == 0:
            print(f"  Iter {i + 1:3d}/{max_iter} | Best Makespan: {best_fitness:.2f}")

    return best_solution, best_fitness, convergence_curve

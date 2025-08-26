import numpy as np
import random
import time
import copy
from collections import deque
from utils import single_function



# ===================================================================
# 模块 2: 禁忌搜索算子 (与之前版本相同)
# ===================================================================
def generate_initial_solution(jobs_num, jobs_data):
    """生成一个随机的初始解"""
    operations_num = [len(job) for job in jobs_data]
    os_part = [i for i, num in enumerate(operations_num) for _ in range(num)]
    random.shuffle(os_part)
    ma_part = [random.randint(0, len(jobs_data[j][o]) - 1) for j in range(jobs_num) for o in range(operations_num[j])]
    return {'os': os_part, 'ma': ma_part}


def get_neighborhood(solution, jobs_data, size):
    """为单个解生成邻域"""
    neighborhood = [];
    ops_per_job = [len(job) for job in jobs_data]
    for _ in range(size):
        neighbor = copy.deepcopy(solution);
        move = None
        if random.random() < 0.5:
            i, j = random.sample(range(len(solution['os'])), 2)
            while solution['os'][i] == solution['os'][j] and len(solution['os']) > 2:
                i, j = random.sample(range(len(solution['os'])), 2)
            neighbor['os'][i], neighbor['os'][j] = neighbor['os'][j], neighbor['os'][i];
            move = ('os', min(i, j), max(i, j))
        else:
            ma_idx = random.randint(0, len(solution['ma']) - 1);
            total_ops = 0
            for j_idx, count in enumerate(ops_per_job):
                if total_ops + count > ma_idx:
                    op_idx = ma_idx - total_ops
                    if len(jobs_data[j_idx][op_idx]) > 1:
                        original_choice = neighbor['ma'][ma_idx]
                        new_choice = random.randint(0, len(jobs_data[j_idx][op_idx]) - 1)
                        while new_choice == original_choice:
                            new_choice = random.randint(0, len(jobs_data[j_idx][op_idx]) - 1)
                        neighbor['ma'][ma_idx] = new_choice;
                        move = ('ma', ma_idx, new_choice)
                    break
                total_ops += count
        if move: neighborhood.append((neighbor, move))
    return neighborhood



# ===================================================================
# 模块 4: TS 主执行函数
# ===================================================================
def run_tabu_search(jobs_num: int, machines_num: int, jobs_data: list, strategy_rate: list,
                          max_iter: int, function: str, neighbor_size=50, tabu_tenure=20, show_progress=True):
    """
    执行一次完整的禁忌搜索算法。
    返回: 最优解，最优适应度，以及收敛过程数据。
    """
    current_sol = generate_initial_solution(jobs_num, jobs_data)
    best_sol_ever = current_sol

    current_fit = single_function(current_sol, jobs_num, machines_num, jobs_data, function)
    best_fit_ever = current_fit

    tabu_list = deque(maxlen=tabu_tenure)
    convergence_curve = []

    for i in range(max_iter):
        neighborhood = get_neighborhood(current_sol, jobs_data, neighbor_size)
        best_neighbor, best_neighbor_fit, best_move = None, float('inf'), None

        for neighbor, move in neighborhood:
            fit = single_function(neighbor, jobs_num, machines_num, jobs_data, function)

            if move not in tabu_list:
                if fit < best_neighbor_fit:
                    best_neighbor, best_neighbor_fit, best_move = neighbor, fit, move
            elif fit < best_fit_ever:  # Aspiration Criterion
                best_neighbor, best_neighbor_fit, best_move = neighbor, fit, move
                break

        if best_neighbor:
            current_sol, current_fit = best_neighbor, best_neighbor_fit
            tabu_list.append(best_move)
            if current_fit < best_fit_ever:
                best_fit_ever = current_fit
                best_sol_ever = current_sol

        convergence_curve.append(best_fit_ever)  # 记录每次迭代后的历史最优值

        if show_progress and (i + 1) % 10 == 0:
            print(f"  Iter {i + 1:3d}/{max_iter} | Best Makespan: {best_fit_ever:.2f}")

    return best_sol_ever, best_fit_ever, convergence_curve

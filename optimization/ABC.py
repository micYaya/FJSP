import numpy as np
import random
import copy
from utils import initialize_population, single_function

# =========================================================================================
# 人工蜂群算法 (Artificial Bee Colony, ABC) 说明
# -----------------------------------------------------------------------------------------
# 角色:
#   1) 雇佣蜂 (Employed Bees): 绑定到各自的食物源(解)，对其进行邻域搜索并尝试改进
#   2) 观察蜂 (Onlooker Bees): 根据雇佣蜂食物源质量的概率分布选择食物源并进行改进
#   3) 侦察蜂 (Scout Bees): 当某食物源长时间未改进(试探次数超过 limit) 时被放弃并随机重置
#
# 核心循环阶段:
#   A. Employed Bee Phase: 针对每个食物源产生邻域解，若更优则替换
#   B. Onlooker Bee Phase: 依据适应度构建概率，按概率抽样进一步改进
#   C. Scout Bee Phase: 试探次数超过阈值的食物源被重新随机生成
#
# 关键变量:
#   food_sources: 当前所有食物源（解）列表
#   fitnesses:    各食物源的目标值（越小越好，本实现按最小化）
#   trials:       各食物源连续未改进的次数
#   best_solution / best_fitness: 历史全局最优
#   convergence_curve: 每次迭代后的全局最优值轨迹
#
# 在FJSP背景下:
#   解 = {'os': 工序顺序列表, 'ma': 机器指派列表}
#   通过 single_function(...) 对不同目标函数（如 makespan）求值
# =========================================================================================


def generate_random_solution(jobs_num, jobs_data):
    """生成一个随机蜜源（解）。返回字典:
       os: 操作顺序编码(Operation Sequence)
       ma: 机器选择编码(Machine Assignment)"""
    operations_num = [len(job) for job in jobs_data]  # 每个工件的工序数列表
    os_part = [i for i, num in enumerate(operations_num) for _ in range(num)]  # 展开工件索引
    random.shuffle(os_part)  # 随机打乱操作顺序
    # 为每个工序随机选择可行机器（用索引表示）
    ma_part = [random.randint(0, len(jobs_data[j][o]) - 1)
               for j in range(jobs_num)
               for o in range(operations_num[j])]
    return {'os': os_part, 'ma': ma_part}  # 返回构造的解（蜜源）


def generate_neighbor_solution(solution, jobs_data):
    """在给定蜜源的邻域内生成一个新解:
       50% 概率交换两个操作顺序
       50% 概率随机改变某个工序的机器指派"""
    neighbor = copy.deepcopy(solution)  # 深拷贝，避免原解被修改
    if random.random() < 0.5:
        # 交换 OS 中两个位置
        idx1, idx2 = random.sample(range(len(neighbor['os'])), 2)  # 随机选两个不同索引
        neighbor['os'][idx1], neighbor['os'][idx2] = neighbor['os'][idx2], neighbor['os'][idx1]  # 交换
    else:
        ops_per_job = [len(job) for job in jobs_data]  # 每个工件的工序数
        ma_idx = random.randint(0, len(neighbor['ma']) - 1)  # 选择一个机器指派位置
        total_ops = 0  # 累计工序数（用于定位是哪个工件的第几道工序）
        job_idx, op_idx = -1, -1  # 初始化目标工件和工序索引
        for i, count in enumerate(ops_per_job):  # 遍历工件
            if total_ops + count > ma_idx:  # 定位当前ma_idx属于此工件
                job_idx, op_idx = i, ma_idx - total_ops  # 计算工序在该工件中的局部索引
                break
            total_ops += count  # 否则继续累计
        if job_idx != -1 and len(jobs_data[job_idx][op_idx]) > 1:  # 若该工序有多台可行机器
            original_choice = neighbor['ma'][ma_idx]  # 原机器选择
            new_choice = random.randint(0, len(jobs_data[job_idx][op_idx]) - 1)  # 随机新机器
            while new_choice == original_choice:  # 保证发生改变
                new_choice = random.randint(0, len(jobs_data[job_idx][op_idx]) - 1)
            neighbor['ma'][ma_idx] = new_choice  # 更新机器指派
    return neighbor  # 返回邻域解


# ===================================================================
# 模块 4: ABC 主执行函数
# ===================================================================
def run_abc_algorithm(jobs_num: int,
                      machines_num: int,
                      jobs_data: list,
                      strategy_rate: list,
                      max_iter: int,
                      function: str,
                      limit=20,
                      show_progress=True):
    """
    执行一次人工蜂群算法(最小化目标)。
    参数:
        jobs_num: 工件数量
        machines_num: 机器数量
        jobs_data: 数据结构，jobs_data[j][o] = [(machine_id, time), ...]
        strategy_rate: 初始生成解的策略配比 (传递给 initialize_population)
        max_iter: 最大迭代次数
        function: 目标函数名称（传递给 single_function）
        limit: 连续未改进次数上限，超出触发侦察蜂阶段
        show_progress: 是否周期打印进度
    返回:
        best_solution: 最优解（字典，含 'os' 与 'ma'）
        best_fitness: 最优适应度（目标值）
        convergence_curve: 历史最优值轨迹列表
    """
    food_sources = initialize_population(jobs_num, machines_num, jobs_data, strategy_rate)  # 初始化种群
    pop_size = sum(strategy_rate)  # 种群大小
    fitnesses = [single_function(sol, jobs_num, machines_num, jobs_data, function)
                 for sol in food_sources]  # 计算所有初始食物源适应度
    trials = [0] * pop_size  # 每个食物源未改进次数初始化为0

    best_fitness = min(fitnesses)  # 当前全局最优适应度
    best_solution = food_sources[fitnesses.index(best_fitness)]  # 对应全局最优解
    convergence_curve = []  # 用于记录每次迭代后的全局最优值

    for i in range(max_iter):  # 主循环：迭代次数
        # -------------------- Employed Bee Phase --------------------
        for j in range(pop_size):  # 遍历每个食物源
            neighbor = generate_neighbor_solution(food_sources[j], jobs_data)  # 生成邻域解
            neighbor_fit = single_function(neighbor, jobs_num, machines_num, jobs_data, function)  # 计算邻域适应度
            if neighbor_fit < fitnesses[j]:  # 若邻域解更优
                food_sources[j], fitnesses[j], trials[j] = neighbor, neighbor_fit, 0  # 接受新解并重置试探次数
            else:
                trials[j] += 1  # 未改进则试探次数+1

        # -------------------- Onlooker Bee Phase --------------------
        qualities = [1 / (1 + f) for f in fitnesses]  # 将目标值转为质量(值越小质量越高)
        total_quality = sum(qualities)  # 质量总和
        if total_quality == 0:  # 极端情况防除零
            continue
        probabilities = [q / total_quality for q in qualities]  # 归一化概率

        for _ in range(pop_size):  # 观察蜂按概率多次选择
            chosen_idx = np.random.choice(range(pop_size), p=probabilities)  # 按概率选一个食物源
            neighbor = generate_neighbor_solution(food_sources[chosen_idx], jobs_data)  # 生成邻域解
            neighbor_fit = single_function(neighbor, jobs_num, machines_num, jobs_data, function)  # 计算适应度
            if neighbor_fit < fitnesses[chosen_idx]:  # 更优则替换
                food_sources[chosen_idx], fitnesses[chosen_idx], trials[chosen_idx] = neighbor, neighbor_fit, 0
            else:
                trials[chosen_idx] += 1  # 否则增加试探次数

        # -------------------- Scout Bee Phase --------------------
        for j in range(pop_size):  # 遍历所有食物源
            if trials[j] > limit:  # 超过未改进阈值
                food_sources[j] = generate_random_solution(jobs_num, jobs_data)  # 随机重置
                fitnesses[j] = single_function(food_sources[j], jobs_num, machines_num, jobs_data, function)  # 重新评估
                trials[j] = 0  # 重置试探次数

        current_best_fitness = min(fitnesses)  # 本轮后的最优值
        if current_best_fitness < best_fitness:  # 若优于历史最优
            best_fitness = current_best_fitness  # 更新全局最优值
            best_solution = food_sources[fitnesses.index(best_fitness)]  # 更新全局最优解

        convergence_curve.append(best_fitness)  # 记录当前全局最优进化轨迹

        if show_progress and (i + 1) % 10 == 0:  # 每10代输出一次
            print(f"  Iter {i + 1:3d}/{max_iter} | Best Makespan: {best_fitness:.2f}")  # 进度日志

    return best_solution, best_fitness, convergence_curve  # 返回最终结果三元组

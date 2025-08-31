import time
import numpy as np
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.optimize import minimize
from pymoo.termination import get_termination
from pymoo.visualization.scatter import Scatter

from utils import (read_fjsp_data_from_txt, decode_chromosome, print_decoding_results,
                   FJSPProblem, FJSP_Sampling, FJSP_Crossover, FJSP_Mutation, MyDuplicateElimination)

# =========================================================================================================
# 3. 主执行逻辑
# =========================================================================================================

if __name__ == '__main__':

    # --- 配置区域 ---
    FILE_PATH = "dataset/Mk01.txt"  # 数据集文件路径
    POP_SIZE = 50
    N_GENERATIONS = 100
    OBJECTIVES = ["makespan", "jobs_time_var"]  # 优化目标: "makespan" 和 "load"

    # 初始化策略 [random, local, global] 的比例
    # 总数必须等于 POP_SIZE
    strategy_distribution = [10, 20, 20]
    assert sum(strategy_distribution) == POP_SIZE, "策略数量总和必须等于种群大小"

    # --- 1. 加载数据 ---
    jobs_num, machines_num, jobs_data = read_fjsp_data_from_txt(FILE_PATH)
    print(f"问题: {FILE_PATH} | 工件数: {jobs_num} | 机器数: {machines_num}")

    # --- 2. 实例化所有组件 ---
    problem = FJSPProblem(jobs_num, machines_num, jobs_data, OBJECTIVES)

    sampling = FJSP_Sampling(jobs_num, machines_num, jobs_data, strategy_distribution)

    crossover = FJSP_Crossover()

    mutation = FJSP_Mutation(prob=0.3)

    # --- 3. 配置算法 ---
    algorithm = NSGA2(
        pop_size=POP_SIZE,
        sampling=sampling,
        crossover=crossover,
        mutation=mutation,
        eliminate_duplicates=MyDuplicateElimination()  # <--- 使用自定义的去重器！
    )

    termination = get_termination("n_gen", N_GENERATIONS)

    # --- 4. 运行优化 ---
    start_time = time.time()
    res = minimize(problem,
                   algorithm,
                   termination,
                   seed=1,
                   save_history=True,
                   verbose=True)
    end_time = time.time()

    print(f"\n优化完成, 总耗时: {end_time - start_time:.2f} 秒")

    # --- 5. 结果分析 ---

    # 获取帕累托最优解集
    F = res.F  # 目标函数值 (帕累托前沿)
    X = res.X  # 对应的决策变量 (染色体)

    print("\n--- 帕累托最优解集的目标值 ---")
    print(F)

    # 可视化帕累托前沿
    plot = Scatter(title="Pareto Front",
                   legend=True,
                   labels=[obj.capitalize() for obj in OBJECTIVES])
    plot.add(F, label="Solutions")
    plot.show()

    # 展示一个最优解的详细信息 (例如，makespan最小的那个)
    if F.shape[0] > 0:
        best_makespan_idx = np.argmin(F[:, 0])
        best_individual = X[best_makespan_idx, 0]

        print(f"\n--- 展示Makespan最小的解 (Makespan: {F[best_makespan_idx, 0]}, Load: {F[best_makespan_idx, 1]}) ---")
        best_data_table = decode_chromosome(best_individual, jobs_num, machines_num, jobs_data)
        print_decoding_results(best_data_table, jobs_num, machines_num)
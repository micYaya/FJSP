# 文件名: run_fjsp_moead.py
# (最终版 - 不再依赖 sld 库)

import time
import numpy as np

# pymoo 核心库
from pymoo.algorithms.moo.moead import MOEAD
# from pymoo.decomposition.sld import SLD  <--- 我们不再需要这一行了！
from pymoo.optimize import minimize
from pymoo.termination import get_termination
from pymoo.visualization.scatter import Scatter

# 从公共模块导入所有需要的组件
from utils import read_fjsp_data_from_txt, decode_chromosome, print_decoding_results
from utils import (
    FJSPProblem,
    FJSP_Sampling,
    FJSP_Crossover,
    FJSP_Mutation
)


# =====================================================================================
# 步骤1: 添加我们自己的权重向量生成函数来替代 SLD
# =====================================================================================
def generate_sld_vectors(n_partitions, n_obj):
    """
    手动生成系统化分层设计的权重向量(ref_dirs)。
    这完全替代了 pymoo.decomposition.sld.SLD 的功能。

    :param n_partitions: 沿超平面划分的数量 (H)
    :param n_obj: 目标数量 (n)
    :return: 一个 (N, n_obj) 的 numpy 数组，包含所有权重向量
    """
    if n_obj == 2:
        # 对于2维目标，情况非常简单
        return np.array([[i / n_partitions, (n_partitions - i) / n_partitions] for i in range(n_partitions + 1)])
    else:
        # 对于更高维度，使用递归方法生成
        ref_dirs = []

        def _recursive_gen(vector, remaining_sum, remaining_obj):
            if remaining_obj == 1:
                vector.append(remaining_sum)
                ref_dirs.append(np.array(vector))
            else:
                for i in range(remaining_sum + 1):
                    new_vector = vector + [i]
                    _recursive_gen(new_vector, remaining_sum - i, remaining_obj - 1)

        _recursive_gen([], n_partitions, n_obj)
        return np.array(ref_dirs) / n_partitions


if __name__ == '__main__':

    # --- 配置区域 ---
    config = {
        "FILE_PATH": "dataset/Mk01.txt",
        "N_PARTITIONS": 99,
        "N_GENERATIONS": 100,
        "OBJECTIVES": ["makespan", "energy"],
        "N_NEIGHBORS": 15,
        "PROB_NEIGHBOR_MATING": 0.9,
        "MUTATION_PROB": 0.3,
        "SEED": 1
    }

    POP_SIZE = config["N_PARTITIONS"] + 1

    base_count = POP_SIZE // 3
    remainder = POP_SIZE % 3
    strategy_distribution = [base_count] * 3
    for i in range(remainder):
        strategy_distribution[i] += 1

    # --- 1. 加载数据 ---
    jobs_num, machines_num, jobs_data = read_fjsp_data_from_txt(config["FILE_PATH"])
    print(f"问题: {config['FILE_PATH']} | 工件数: {jobs_num} | 机器数: {machines_num}")
    print(f"算法: MOEA/D | 种群大小: {POP_SIZE} | 迭代代数: {config['N_GENERATIONS']}")

    # --- 2. 实例化公共组件 ---
    problem = FJSPProblem(jobs_num, machines_num, jobs_data, config["OBJECTIVES"])
    sampling = FJSP_Sampling(jobs_num, machines_num, jobs_data, strategy_distribution)
    crossover = FJSP_Crossover()
    mutation = FJSP_Mutation(prob=config["MUTATION_PROB"])

    # --- 3. 配置MOEA/D算法 ---

    # 步骤2: 使用我们自己的函数来生成 ref_dirs，彻底绕开问题
    ref_dirs = generate_sld_vectors(n_partitions=config["N_PARTITIONS"], n_obj=len(config["OBJECTIVES"]))

    algorithm = MOEAD(
        ref_dirs=ref_dirs,
        n_neighbors=config["N_NEIGHBORS"],
        prob_neighbor_mating=config["PROB_NEIGHBOR_MATING"],
        sampling=sampling,
        crossover=crossover,
        mutation=mutation,
    )

    termination = get_termination("n_gen", config["N_GENERATIONS"])

    # --- 4. 运行优化 ---
    start_time = time.time()
    res = minimize(problem,
                   algorithm,
                   termination,
                   seed=config["SEED"],
                   save_history=True,
                   verbose=True)
    end_time = time.time()

    print(f"\n优化完成, 总耗时: {end_time - start_time:.2f} 秒")

    # --- 5. 结果分析 ---
    F = res.F
    X = res.X
    print("\n--- 帕累托最优解集的目标值 ---")
    print(F)

    plot = Scatter(title="Pareto Front (MOEA/D)",
                   legend=True,
                   labels=[obj.capitalize() for obj in config["OBJECTIVES"]])
    plot.add(F, label="Solutions")
    plot.show()

    if F.shape[0] > 0:
        best_makespan_idx = np.argmin(F[:, 0])
        best_individual = X[best_makespan_idx, 0]
        print(
            f"\n--- 展示Makespan最小的解 (Makespan: {F[best_makespan_idx, 0]}, Energy: {F[best_makespan_idx, 1]}) ---")
        best_data_table = decode_chromosome(best_individual, jobs_num, machines_num, jobs_data)
        print_decoding_results(best_data_table, jobs_num, machines_num)
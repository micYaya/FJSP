import time
import numpy as np
import matplotlib.pyplot as plt
import os
from datetime import datetime

# 设置matplotlib支持中文显示
plt.rcParams['font.sans-serif'] = ['SimHei']  # 使用黑体
plt.rcParams['axes.unicode_minus'] = False  # 正常显示负号

# pymoo 核心库
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.moo.moead import MOEAD
from pymoo.optimize import minimize
from pymoo.termination import get_termination

# 从公共模块导入所有需要的组件
from utils import (read_fjsp_data_from_txt, decode_chromosome, print_decoding_results,
                   FJSPProblem, FJSP_Sampling, FJSP_Crossover, FJSP_Mutation, MyDuplicateElimination)


def generate_sld_vectors(n_partitions, n_obj):
    """
    生成系统化分层设计的权重向量(ref_dirs)。
    """
    if n_obj == 2:
        return np.array([[i / n_partitions, (n_partitions - i) / n_partitions] for i in range(n_partitions + 1)])
    else:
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


def run_nsga2(problem, sampling, crossover, mutation, pop_size, n_generations, seed=1):
    """运行NSGA-II算法"""
    print("=" * 60)
    print("开始运行 NSGA-II 算法...")
    print("=" * 60)
    
    algorithm = NSGA2(
        pop_size=pop_size,
        sampling=sampling,
        crossover=crossover,
        mutation=mutation,
        eliminate_duplicates=MyDuplicateElimination()
    )
    
    termination = get_termination("n_gen", n_generations)
    
    start_time = time.time()
    res = minimize(problem, algorithm, termination, seed=seed, save_history=True, verbose=True)
    end_time = time.time()
    
    runtime = end_time - start_time
    print(f"NSGA-II 完成, 耗时: {runtime:.2f} 秒")
    
    return res, runtime


def run_moead(problem, sampling, crossover, mutation, n_partitions, n_generations, objectives, seed=1):
    """运行MOEA/D算法"""
    print("=" * 60)
    print("开始运行 MOEA/D 算法...")
    print("=" * 60)
    
    ref_dirs = generate_sld_vectors(n_partitions=n_partitions, n_obj=len(objectives))
    
    algorithm = MOEAD(
        ref_dirs=ref_dirs,
        n_neighbors=15,
        prob_neighbor_mating=0.9,
        sampling=sampling,
        crossover=crossover,
        mutation=mutation,
    )
    
    termination = get_termination("n_gen", n_generations)
    
    start_time = time.time()
    res = minimize(problem, algorithm, termination, seed=seed, save_history=True, verbose=True)
    end_time = time.time()
    
    runtime = end_time - start_time
    print(f"MOEA/D 完成, 耗时: {runtime:.2f} 秒")
    
    return res, runtime


def get_chinese_label(objective):
    """将英文目标函数名转换为中文"""
    label_map = {
        "makespan": "最大完工时间",
        "energy": "能耗",
        "load": "负载均衡"
    }
    return label_map.get(objective, objective)


def create_comparison_plot(nsga2_F, moead_F, objectives, save_path):
    """创建对比图"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # 获取中文标签
    xlabel_chinese = get_chinese_label(objectives[0])
    ylabel_chinese = get_chinese_label(objectives[1])
    
    # NSGA-II 子图
    ax1.scatter(nsga2_F[:, 0], nsga2_F[:, 1], c='blue', alpha=0.7, s=50, label='NSGA-II Solutions')
    ax1.set_xlabel(xlabel_chinese)
    ax1.set_ylabel(ylabel_chinese)
    ax1.set_title('NSGA-II 帕累托前沿')
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    # MOEA/D 子图
    ax2.scatter(moead_F[:, 0], moead_F[:, 1], c='red', alpha=0.7, s=50, label='MOEA/D Solutions')
    ax2.set_xlabel(xlabel_chinese)
    ax2.set_ylabel(ylabel_chinese)
    ax2.set_title('MOEA/D 帕累托前沿')
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"对比图已保存到: {save_path}")
    plt.show()


def create_overlay_plot(nsga2_F, moead_F, objectives, save_path):
    """创建重叠对比图"""
    plt.figure(figsize=(10, 8))
    
    # 获取中文标签
    xlabel_chinese = get_chinese_label(objectives[0])
    ylabel_chinese = get_chinese_label(objectives[1])
    
    plt.scatter(nsga2_F[:, 0], nsga2_F[:, 1], c='blue', alpha=0.7, s=50, label='NSGA-II', marker='o')
    plt.scatter(moead_F[:, 0], moead_F[:, 1], c='red', alpha=0.7, s=50, label='MOEA/D', marker='^')
    
    plt.xlabel(xlabel_chinese)
    plt.ylabel(ylabel_chinese)
    plt.title('NSGA-II vs MOEA/D 帕累托前沿对比')
    plt.grid(True, alpha=0.3)
    plt.legend()
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"重叠对比图已保存到: {save_path}")
    plt.show()


def save_results_to_file(nsga2_res, moead_res, nsga2_runtime, moead_runtime, 
                        jobs_num, machines_num, jobs_data, objectives, save_path):
    """保存结果到文件"""
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write("FJSP多目标优化算法对比结果\n")
        f.write("=" * 80 + "\n\n")
        f.write(f"生成时间: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
        f.write(f"工件数: {jobs_num}, 机器数: {machines_num}\n")
        f.write(f"优化目标: {objectives}\n\n")
        
        # NSGA-II 结果
        f.write("NSGA-II 算法结果:\n")
        f.write("-" * 40 + "\n")
        f.write(f"运行时间: {nsga2_runtime:.2f} 秒\n")
        f.write(f"帕累托解数量: {len(nsga2_res.F)}\n")
        f.write("帕累托前沿点:\n")
        for i, point in enumerate(nsga2_res.F):
            f.write(f"  解{i+1}: {objectives[0]}={point[0]:.2f}, {objectives[1]}={point[1]:.2f}\n")
        
        # 最佳makespan解
        best_makespan_idx = np.argmin(nsga2_res.F[:, 0])
        f.write(f"\n最佳{objectives[0]}解详情:\n")
        f.write(f"  {objectives[0]}: {nsga2_res.F[best_makespan_idx, 0]:.2f}\n")
        f.write(f"  {objectives[1]}: {nsga2_res.F[best_makespan_idx, 1]:.2f}\n")
        
        f.write("\n\n")
        
        # MOEA/D 结果
        f.write("MOEA/D 算法结果:\n")
        f.write("-" * 40 + "\n")
        f.write(f"运行时间: {moead_runtime:.2f} 秒\n")
        f.write(f"帕累托解数量: {len(moead_res.F)}\n")
        f.write("帕累托前沿点:\n")
        for i, point in enumerate(moead_res.F):
            f.write(f"  解{i+1}: {objectives[0]}={point[0]:.2f}, {objectives[1]}={point[1]:.2f}\n")
        
        # 最佳makespan解
        best_makespan_idx = np.argmin(moead_res.F[:, 0])
        f.write(f"\n最佳{objectives[0]}解详情:\n")
        f.write(f"  {objectives[0]}: {moead_res.F[best_makespan_idx, 0]:.2f}\n")
        f.write(f"  {objectives[1]}: {moead_res.F[best_makespan_idx, 1]:.2f}\n")
        
        # 对比分析
        f.write("\n\n算法对比分析:\n")
        f.write("-" * 40 + "\n")
        f.write(f"运行时间对比: NSGA-II {nsga2_runtime:.2f}s vs MOEA/D {moead_runtime:.2f}s\n")
        f.write(f"解集数量对比: NSGA-II {len(nsga2_res.F)} vs MOEA/D {len(moead_res.F)}\n")
        
        nsga2_best_makespan = np.min(nsga2_res.F[:, 0])
        moead_best_makespan = np.min(moead_res.F[:, 0])
        f.write(f"最佳{objectives[0]}对比: NSGA-II {nsga2_best_makespan:.2f} vs MOEA/D {moead_best_makespan:.2f}\n")
    
    print(f"详细结果已保存到: {save_path}")


if __name__ == '__main__':
    
    # --- 配置区域 ---
    config = {
        "FILE_PATH": "dataset/Mk01.txt",
        "POP_SIZE": 50,
        "N_GENERATIONS": 100,
        "OBJECTIVES": ["makespan", "energy"],
        "MUTATION_PROB": 0.3,
        "SEED": 1
    }
    
    # 创建结果保存目录
    results_dir = "comparison_results"
    if not os.path.exists(results_dir):
        os.makedirs(results_dir)
    
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    
    # --- 1. 加载数据 ---
    jobs_num, machines_num, jobs_data = read_fjsp_data_from_txt(config["FILE_PATH"])
    print(f"问题: {config['FILE_PATH']} | 工件数: {jobs_num} | 机器数: {machines_num}")
    print(f"优化目标: {config['OBJECTIVES']}")
    print(f"种群大小: {config['POP_SIZE']} | 迭代代数: {config['N_GENERATIONS']}")
    
    # --- 2. 准备公共组件 ---
    problem = FJSPProblem(jobs_num, machines_num, jobs_data, config["OBJECTIVES"])
    
    # NSGA-II 的策略分布
    strategy_distribution = [10, 20, 20]  # [random, local, global]
    sampling_nsga2 = FJSP_Sampling(jobs_num, machines_num, jobs_data, strategy_distribution)
    
    # MOEA/D 的策略分布
    n_partitions = config["POP_SIZE"] - 1
    pop_size_moead = n_partitions + 1
    base_count = pop_size_moead // 3
    remainder = pop_size_moead % 3
    strategy_distribution_moead = [base_count] * 3
    for i in range(remainder):
        strategy_distribution_moead[i] += 1
    sampling_moead = FJSP_Sampling(jobs_num, machines_num, jobs_data, strategy_distribution_moead)
    
    crossover = FJSP_Crossover()
    mutation = FJSP_Mutation(prob=config["MUTATION_PROB"])
    
    # --- 3. 运行算法 ---
    print("\n开始算法对比实验...")
    
    # 运行 NSGA-II
    nsga2_res, nsga2_runtime = run_nsga2(
        problem, sampling_nsga2, crossover, mutation, 
        config["POP_SIZE"], config["N_GENERATIONS"], config["SEED"]
    )
    
    # 运行 MOEA/D
    moead_res, moead_runtime = run_moead(
        problem, sampling_moead, crossover, mutation,
        n_partitions, config["N_GENERATIONS"], config["OBJECTIVES"], config["SEED"]
    )
    
    # --- 4. 生成对比图 ---
    print("\n生成对比图...")
    
    # 分离子图
    comparison_plot_path = f"{results_dir}/comparison_subplots_{timestamp}.png"
    create_comparison_plot(nsga2_res.F, moead_res.F, config["OBJECTIVES"], comparison_plot_path)
    
    # 重叠图
    overlay_plot_path = f"{results_dir}/comparison_overlay_{timestamp}.png"
    create_overlay_plot(nsga2_res.F, moead_res.F, config["OBJECTIVES"], overlay_plot_path)
    
    # --- 5. 保存结果 ---
    results_file_path = f"{results_dir}/comparison_results_{timestamp}.txt"
    save_results_to_file(
        nsga2_res, moead_res, nsga2_runtime, moead_runtime,
        jobs_num, machines_num, jobs_data, config["OBJECTIVES"], results_file_path
    )
    
    # --- 6. 控制台输出摘要 ---
    print("\n" + "=" * 80)
    print("算法对比实验完成！")
    print("=" * 80)
    print(f"NSGA-II: {len(nsga2_res.F)} 个解, 耗时 {nsga2_runtime:.2f}s, 最佳{config['OBJECTIVES'][0]} {np.min(nsga2_res.F[:, 0]):.2f}")
    print(f"MOEA/D:  {len(moead_res.F)} 个解, 耗时 {moead_runtime:.2f}s, 最佳{config['OBJECTIVES'][0]} {np.min(moead_res.F[:, 0]):.2f}")
    print(f"\n结果文件保存在: {results_dir}/ 目录下")
    print("=" * 80)

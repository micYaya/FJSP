import numpy as np
from numpy import ndarray
import matplotlib.pyplot as plt


def plot_gantt_chart(data_table: ndarray, jobs_num: int, model_name: str):
    """绘制甘特图。"""
    colors = plt.cm.viridis(np.linspace(0, 1, jobs_num))
    fig, ax = plt.subplots(figsize=(15, 8))
    for i in range(data_table.shape[0]):
        job, op, machine, start, finish, duration = [int(data_table[i, 0]), int(data_table[i, 1]),
                                                     int(data_table[i, 2]), data_table[i, 3], data_table[i, 4],
                                                     data_table[i, 5]]
        ax.barh(y=machine, width=duration, left=start, height=0.8, align='center', color=colors[job], edgecolor='black')
        if duration > 0.5: ax.text(start + duration / 2, machine, f"J{job}-O{op}", ha='center', va='center',
                                   color='white', fontsize=8)
    unique_machines = np.unique(data_table[:, 2]).astype(int)
    ax.set_yticks(unique_machines)
    ax.set_yticklabels(unique_machines)
    ax.invert_yaxis()
    ax.set_xlabel("Time")
    ax.set_ylabel("Machine ID")
    ax.set_title(f"{model_name} Gantt Chart", fontsize=16)
    ax.grid(axis='x', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.show()


def plot_convergence_curve(convergence_data: list, model_name: str):
    """绘制收敛曲线。"""
    plt.figure(figsize=(10, 6))
    plt.plot(convergence_data, marker='o', linestyle='-', markersize=4)
    plt.title(f"{model_name} Convergence Curve")
    plt.xlabel("Iteration")
    plt.ylabel("fitness score")
    plt.grid(False)
    plt.show()


def plot_box_plot(results: list, model_name: str, run_num: int):
    """绘制箱形图以对比多次运行结果。"""
    plt.figure(figsize=(10, 7))
    plt.boxplot(results, labels=[model_name], patch_artist=True, boxprops=dict(facecolor='orange', color='red'),
                medianprops=dict(color='blue', linewidth=2))
    plt.title(f"{model_name} Performance over {run_num} Runs", fontsize=16)
    plt.ylabel("fitness score")
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.show()


# 目标函数名称映射
OBJECTIVE_NAMES = {
    'makespan': '最大完工时间',
    'energy': '能耗',
    'jobs_time_var': '各工件完成时间方差',
    'machines_time_var': '各机器负载时间方差',
    'energy_var': '能耗方差'
}

def plot_algorithms_comparison(convergence_data_dict: dict, dataset_name: str, objective: str, save_path: str):
    """绘制多算法对比的子图。
    
    Args:
        convergence_data_dict: 字典，键为算法名称，值为收敛数据列表
        dataset_name: 数据集名称
        objective: 目标函数名称
        save_path: 保存路径
    """
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    axes = axes.flatten()
    
    algorithms = ['GA', 'GA+TS', 'ABC', 'TS']
    colors = ['blue', 'red', 'green', 'orange']
    
    # 获取目标函数的中文名称
    objective_chinese = OBJECTIVE_NAMES.get(objective, objective)
    
    for i, algorithm in enumerate(algorithms):
        if algorithm in convergence_data_dict:
            axes[i].plot(convergence_data_dict[algorithm], color=colors[i], linewidth=2)
        axes[i].set_title(f'{algorithm}', fontsize=14, fontweight='bold')
        axes[i].set_xlabel('迭代次数', fontsize=12)
        axes[i].set_ylabel('适应度值', fontsize=12)
        axes[i].grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
        axes[i].set_facecolor('white')
    
    plt.suptitle(f'{dataset_name} - {objective_chinese}算法对比', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
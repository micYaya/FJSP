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
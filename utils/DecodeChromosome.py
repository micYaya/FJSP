from typing import Tuple
import matplotlib.pyplot as plt
import numpy as np
from numpy import ndarray


def decode_chromosome(individual: dict, jobs_num: int, machines_num: int, jobs_data: list) -> ndarray:
    """
    解码一个染色体，生成调度方案和各项指标。

    :param individual: 包含 'os' 和 'ma' 键的字典。
    :param jobs_num: 工件数量。
    :param machines_num: 机器数量。
    :param jobs_data: 问题实例数据。
    :return: 包含甘特图、矩阵和makespan的字典。
    """
    os_part = individual['os']
    ma_part = individual['ma']

    machine_finish_time = [0] * machines_num  # 记录每台机器完成上一个任务的时间
    job_finish_time = [0] * jobs_num  # 记录每个工件完成上一个工序的时间
    job_operation_counters = [0] * jobs_num  # 记录每个工件当前进行到第几道工序

    operations_num = [len(job) for job in jobs_data]  # 每个工件的工序数
    ma_start_indices = [0] * (jobs_num + 1)  # 每个工件在MA上的起始位置
    for i in range(jobs_num):
        ma_start_indices[i + 1] = ma_start_indices[i] + operations_num[i]

    data_table = np.zeros((ma_start_indices[jobs_num], 6))  # 输出数据以总工序数为行，6为列（工件索引，工序索引，机器索引，开始时间，结束时间，持续时间）

    for i, job_idx in enumerate(os_part):
        op_idx = job_operation_counters[job_idx]  # 获取工件的工序
        ma_position = ma_start_indices[job_idx] + op_idx  # 获取工件的工序在MA中的位置
        machine_choice_idx = ma_part[ma_position]  # 获取工件的工序选择的机器索引
        machine_id, process_time = jobs_data[job_idx][op_idx][machine_choice_idx]  # 获取工件的工序选择的机器的编号和时间

        # 计算开始和完成时间
        start_time = max(machine_finish_time[machine_id - 1], job_finish_time[job_idx])
        finish_time = start_time + process_time

        # 更新状态
        machine_finish_time[machine_id - 1] = finish_time
        job_finish_time[job_idx] = finish_time
        job_operation_counters[job_idx] += 1

        # 更新输出数据
        data_table[i, 0] = job_idx
        data_table[i, 1] = op_idx
        data_table[i, 2] = machine_id
        data_table[i, 3] = start_time
        data_table[i, 4] = finish_time
        data_table[i, 5] = process_time

    return data_table


def max_finish_time(data_table: ndarray) -> float:
    """输出最终最大完工时间"""
    return np.max(data_table[:, 4])

def jobs_table(data_table: ndarray, jobs_num: int) -> Tuple[list, float]:
    """输出工件信息列表"""
    jobs_data = [[] for _ in range(jobs_num)]
    for data in data_table:
        jobs_data[int(data[0])].append(data[4])
    jobs_finish_time = np.array([data[-1] for data in jobs_data])
    jobs_variance = np.var(jobs_finish_time)
    return jobs_data, float(jobs_variance)

def machines_table(data_table: ndarray, machines_num: int) -> Tuple[list, list, float, float, int]:
    """输出机器信息列表"""
    machines_finish_time = [0 for _ in range(machines_num)]  # 每个机器最后完成的时刻
    machines_energy = [0 for _ in range(machines_num)]  # 每个机器共计工作的时长
    for data in data_table:
        if machines_finish_time[int(data[2]) - 1] < data[4]:
            machines_finish_time[int(data[2]) - 1] = data[4]
        machines_energy[int(data[2]) - 1] += data[5]
    time_variance = np.var(machines_finish_time)  # 每个机器最后完成的时刻的方差
    energy_variance = np.var(machines_energy)  # 每个机器共计工作的时长的方差
    all_energy = sum(machines_energy)  # 所有机器共计工作的时长之和
    return machines_finish_time, machines_energy, float(time_variance), float(energy_variance), all_energy





def print_decoding_results(data_table: ndarray, jobs_num: int, machines_num: int) -> None:
    print("\n" + "=" * 25 + " 解码结果 " + "=" * 25)

    print("\n--- 1. 工件 ---")
    jobs_data, jobs_variance = jobs_table(data_table, jobs_num)
    print("工件工序完工时间矩阵")
    for job in jobs_data:
        print(job)
    print(f"工件完工时间方差：{jobs_variance}")
    print("\n" + "-" * 60)

    print("\n--- 2. 机器 ---")
    machines_finish_time, machines_energy, time_variance, energy_variance, all_energy = machines_table(data_table, machines_num)
    print(f"机器完工时间：{machines_finish_time}")
    print(f"机器完工时间方差：{time_variance}")
    print(f"机器工作时长：{machines_energy}")
    print(f"机器工作时长方差：{energy_variance}")
    print(f"机器总工作时长：{all_energy}")
    print("\n" + "-" * 60)

    print("\n--- 3. 最终最大完工时间 ---")
    print(max_finish_time(data_table))
    print("\n" + "-" * 60)

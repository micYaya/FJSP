import random


def get_minimum_indices(arr: list) -> list:
    """返回数组最小值的所有索引"""
    min_value = min(arr)  # 找到最小值
    # 获取最小值的所有索引
    return [i for i, x in enumerate(arr) if x == min_value]


def get_random_min_index(arr:list) -> int:
    """随机选择一个列表中最小值的索引"""
    min_indices = get_minimum_indices(arr)  # 数组最小值的所有索引
    # 随机选择一个最小值的索引
    return random.choice(min_indices)


def random_strategy(pop_size: int, jobs_num: int, jobs_data: list) -> list:
    """
    使用随机策略对机器选择初始化
    :param pop_size: 种群数
    :param jobs_num: 工件数
    :param jobs_data: 工件与机器相关数据
    :return: 初始化后的种群
    """
    ma_population = []  # 机器选择的种群
    # 遍历种群
    for _ in range(pop_size):
        ma_individual = []  # 机器选择的个体
        # 顺序遍历工件
        for job_idx in range(jobs_num):
            # 顺序遍历每个工件的工序
            for operation_idx in range(len(jobs_data[job_idx])):
                machines_num = len(jobs_data[job_idx][operation_idx])  # 获取对应工件的对应工序的可选机器数
                machine_idx = random.randint(0, machines_num - 1)  # 随机选择一个机器的索引
                ma_individual.append(machine_idx)  # 机器选择的个体添加机器的索引
        ma_population.append(ma_individual)  # 机器选择的种群添加机器选择的个体
    # 返回机器选择的种群
    return ma_population


def local_strategy(pop_size: int, jobs_num: int, machines_num: int, jobs_data: list) -> list:
    """
    使用局部策略对机器选择初始化
    :param pop_size: 种群数
    :param jobs_num: 工件数
    :param machines_num: 机器数
    :param jobs_data: 工件与机器相关数据
    :return: 初始化后的种群
    """
    ma_population = []  # 机器选择的种群
    # 遍历种群
    for _ in range(pop_size):
        ma_individual = []  # 机器选择的个体
        # 顺序遍历工件
        for job_idx in range(jobs_num):
            machines_work = [0] * machines_num  # 每个工件内部的机器工作记录（时长/负荷）
            # 顺序遍历每个工件的工序
            for operation_idx in range(len(jobs_data[job_idx])):
                available_machines_work = [machines_work[machine[0] - 1] + machine[1]
                                           for machine in jobs_data[job_idx][operation_idx]]  # 可选机器对工序的总工作记录
                min_work_idx = get_random_min_index(available_machines_work)  # 可选机器对工序的总工作记录最小值的随机索引
                machines_work[jobs_data[job_idx][operation_idx][min_work_idx][0] - 1] += (
                    jobs_data)[job_idx][operation_idx][min_work_idx][1]  # 机器工作记录的对应机器加上工作记录
                ma_individual.append(min_work_idx)  # 机器选择的个体添加机器的索引
        ma_population.append(ma_individual)  # 机器选择的种群添加机器选择的个体
    # 返回机器选择的种群
    return ma_population


def global_strategy(pop_size: int, jobs_num: int, machines_num: int, jobs_data: list, operations_num: list) -> list:
    """
    使用全局策略对机器选择初始化
    :param pop_size: 种群数
    :param jobs_num: 工件数
    :param machines_num: 机器数
    :param jobs_data: 工件与机器相关数据
    :return: 初始化后的种群
    """
    ma_population = []  # 机器选择的种群

    ma_start_indices = [0] * (jobs_num + 1)  # 前n个是每个工件在ma上的起始位置，最后一个是总工序数
    for i in range(jobs_num):
        ma_start_indices[i + 1] = ma_start_indices[i] + operations_num[i]

    # 遍历种群
    for _ in range(pop_size):
        ma_individual = [None] * ma_start_indices[jobs_num]  # 机器选择的个体
        jobs_order = list(range(jobs_num))  # 获取工件列表（0到n-1）
        random.shuffle(jobs_order)  # 打乱工件列表
        machines_work = [0] * machines_num  # 所有工件共同的机器工作记录（时长/负荷）
        # 随机遍历工件
        for job_idx in jobs_order:
            # 顺序遍历每个工件的工序
            for operation_idx in range(len(jobs_data[job_idx])):
                available_machines_work = [machines_work[machine[0] - 1] + machine[1]
                                           for machine in jobs_data[job_idx][operation_idx]]  # 可选机器对工序的总工作记录
                min_work_idx = get_random_min_index(available_machines_work)  # 可选机器对工序的总工作记录最小值的随机索引
                machine = jobs_data[job_idx][operation_idx][min_work_idx]  # 被选中的机器
                machines_work[machine[0] - 1] += machine[1]  # 机器工作记录的对应机器加上工作记录
                ma_individual[ma_start_indices[job_idx] + operation_idx] = min_work_idx  # 机器选择的个体添加机器的索引
        ma_population.append(ma_individual)  # 机器选择的种群添加机器选择的个体
    # 返回机器选择的种群
    return ma_population


def operation_strategy(pop_size: int, jobs_num: int, operations_num: list) -> list:
    """
    初始化工序排序的种群
    :param pop_size: 种群数
    :param jobs_num: 工件数
    :param jobs_data: 工件与机器相关数据
    :return: 初始化后的种群
    """
    os_population = []  # 工序排序的种群
    # 遍历种群
    for _ in range(pop_size):
        os_individual = []  # 工序排序的个体
        # 遍历工件
        for i in range(jobs_num):
            os_individual.extend([i] * operations_num[i])  # 获取所有工件的工序排序
        random.shuffle(os_individual)  # 打乱工序排序
        os_population.append(os_individual)  # 工序排序的种群添加工序排序的个体
    # 返回工序排序的种群
    return os_population


def initialize_population(jobs_num: int, machines_num: int, jobs_data: list, strategy_rate: list) -> list:
    """
    初始化种群
    :param jobs_num: 工件数
    :param machines_num: 机器数
    :param jobs_data: 工件与机器相关数据
    :param strategy_rate: 随机策略，局部策略，全局策略的种群数量
    :return: 初始化后的种群
    """
    population = []  # 种群

    operations_num = [len(job) for job in jobs_data]  # 每个工件的工序数

    ma_strategies = [
        (random_strategy, {'jobs_num': jobs_num, 'jobs_data': jobs_data}),
        (local_strategy, {'jobs_num': jobs_num, 'machines_num': machines_num, 'jobs_data': jobs_data}),
        (global_strategy,
         {'jobs_num': jobs_num, 'machines_num': machines_num, 'jobs_data': jobs_data, 'operations_num': operations_num})
    ]

    for i, (ma_func, ma_params) in enumerate(ma_strategies):
        pop_count = strategy_rate[i]
        if pop_count == 0:
            continue
        # 为当前策略生成MA和OS部分
        ma_pop = ma_func(pop_size=pop_count, **ma_params)
        os_pop = operation_strategy(pop_count, jobs_num, operations_num)
        for ma_individual, os_individual in zip(ma_pop, os_pop):
            population.append({'ma': ma_individual, 'os': os_individual})

    return population

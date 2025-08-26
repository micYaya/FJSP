from typing import Tuple, List, Any


def read_fjsp_data_from_txt(path: str) -> Tuple[int, int, List[Any]]:
    """从文本文档中获取FJSP数据"""
    with open(path, 'r', encoding='utf-8') as file:
        lines = [line.strip() for line in file]  # 读取每一行数据且清除开头与结尾的多余字符（空格，换行符等）

    # 解析第一行：工件数，机器数，每个工件的每个工序的平均可使用机器数（不需要）
    first_line = list(map(int, lines[0].split()))  # 第一行数据
    jobs_num, machines_num = first_line[0], first_line[1]  # 第一个和第二个分别为工件数和机器数

    # 从第二行开始解析每个工件的每个工序可以使用的机器编号和对应所需时间
    jobs_data = []  # 表示每个工件的每个工序可以使用机器的“编号”和“对应所需时间”（四维列表：工件——工序——机器——（编号，时间））
    # 遍历每个工件
    for i in range(jobs_num):
        job_line = list(map(int, lines[i + 1].split()))  # 每个工件的数据集合列表
        operations_num = job_line[0]  # 第一个数字为工件的工序数
        operations = []  # 表示对应工件的每个工序可以使用机器的“编号”和“对应所需时间”（三维列表：工序——机器——（编号，时间））
        pointer = 1  # 从第二个数字开始（可用机器数 机器编号1 时间1……）

        # 遍历每个工件的每个工序
        for _ in range(operations_num):
            available_machines_num = job_line[pointer]  # 每个工序可用的机器数
            machines_data = []  # 表示对应工件的对应工序可以使用机器的“编号”和“对应所需时间”（二维列表：机器——（编号，时间））
            pointer += 1  # 进入机器编号和时间列表

            # 遍历遍历每个工件的每个工序的每个可使用机器
            for _ in range(available_machines_num):
                machines_data.append((job_line[pointer], job_line[pointer + 1]))  # 添加该机器的编号和所需时间
                pointer += 2  # 跳两个数据（刚刚添加的机器编号和所需时间）

            operations.append(machines_data)  # 添加该工序的可使用机器数据

        jobs_data.append(operations)  # 添加该工件的工序数据

    # 返回工件数，机器数，工件与机器的数据信息
    return jobs_num, machines_num, jobs_data

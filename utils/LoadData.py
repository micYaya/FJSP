from typing import Tuple, List, Any


def read_fjsp_data_from_txt(file_path: str):
    """
    读取FJSP数据文件，兼容处理时间为浮点，忽略首行除前两个整数外的非法/小数 token。
    返回:
        jobs_num: int
        machines_num: int
        jobs_data: list  jobs_data[j][o] = [(machine_id:int, proc_time:float), ...]
    """
    with open(file_path, 'r', encoding='utf-8') as f:
        # 过滤空行与纯注释行
        raw_lines = [ln.strip() for ln in f.readlines() if ln.strip() and not ln.strip().startswith('#')]

    if not raw_lines:
        raise ValueError(f"文件为空: {file_path}")

    # -------- 解析首行: 提取前两个整数 (工件数 / 机器数) --------
    first_tokens = raw_lines[0].split()
    parsed_header = []
    for tok in first_tokens:
        if len(parsed_header) >= 2:
            break
        try:
            # 允许 "5" 或 "5.0" 形式
            val_float = float(tok)
            if abs(val_float - int(val_float)) < 1e-9:
                parsed_header.append(int(val_float))
        except ValueError:
            continue  # 跳过无法转成数字的 token
    if len(parsed_header) < 2:
        raise ValueError(f"首行无法解析得到两个整数 (工件数/机器数), 原始内容: {raw_lines[0]}")
    jobs_num, machines_num = parsed_header

    # -------- 解析后续各行: 每行一个工件全部工序描述 --------
    if len(raw_lines) - 1 < jobs_num:
        raise ValueError(f"文件行数不足: 期望 {jobs_num} 个工件描述, 实际 {len(raw_lines)-1}")

    jobs_data = []
    for j in range(jobs_num):
        line = raw_lines[1 + j]
        tokens = line.split()
        if not tokens:
            raise ValueError(f"第 {j+1} 个工件行为空: 行内容='{line}'")

        idx = 0
        try:
            op_num = int(float(tokens[idx])); idx += 1
        except Exception:
            raise ValueError(f"第 {j+1} 个工件行首字段不是工序数: '{tokens[idx]}' | 行='{line}'")

        operations = []
        for op_id in range(op_num):
            if idx >= len(tokens):
                raise ValueError(f"第 {j+1} 个工件: 工序 {op_id+1} 描述不完整 (缺少可选机器数量) | 行='{line}'")
            try:
                alt_cnt = int(float(tokens[idx])); idx += 1
            except Exception:
                raise ValueError(f"第 {j+1} 个工件: 工序 {op_id+1} 可选机器数量非法: '{tokens[idx-1]}' | 行='{line}'")

            alts = []
            for k in range(alt_cnt):
                if idx + 1 >= len(tokens):
                    raise ValueError(f"第 {j+1} 个工件: 工序 {op_id+1} 第 {k+1} 个(machine,time)不完整 | 行='{line}'")
                try:
                    m_id = int(float(tokens[idx])); proc_time = float(tokens[idx + 1])
                except Exception:
                    raise ValueError(f"第 {j+1} 个工件: 工序 {op_id+1} 第 {k+1} 对(machine,time)解析失败: '{tokens[idx]}','{tokens[idx+1]}' | 行='{line}'")
                idx += 2
                alts.append((m_id, proc_time))
            operations.append(alts)

        # 如有剩余未解析 token，记录提示（不强制报错，可视为注释或冗余）
        if idx < len(tokens):
            leftover = tokens[idx:]
            print(f"[警告] 工件 {j+1} 行存在未解析剩余字段: {leftover}")

        jobs_data.append(operations)

    return jobs_num, machines_num, jobs_data

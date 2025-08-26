from .DecodeChromosome import decode_chromosome, max_finish_time, jobs_table, machines_table


def single_function(individual: dict, jobs_num: int, machines_num: int, jobs_data: list, func_name: str) -> float:
    data_table = decode_chromosome(individual, jobs_num, machines_num, jobs_data)
    if func_name == "makespan":
        return max_finish_time(data_table)
    elif func_name == "energy":
        _, _, _, _, energy = machines_table(data_table, machines_num)
        return energy
    elif func_name == "jobs_time_var":
        _, jobs_time_var = jobs_table(data_table, jobs_num)
        return jobs_time_var
    elif func_name == "machines_time_var":
        _, _, machines_time_var, _, _ = machines_table(data_table, machines_num)
        return machines_time_var
    elif func_name == "energy_var":
        _, _, _, energy_var, _ = machines_table(data_table, machines_num)
        return energy_var
    else:
        raise ValueError('func_name must be "makespan" or "energy"')


def multi_function(individual: dict, jobs_num: int, machines_num: int, jobs_data: list, func_name: list) -> list:
    data_table = decode_chromosome(individual, jobs_num, machines_num, jobs_data)
    max_time = max_finish_time(data_table)
    _, jobs_time_var = jobs_table(data_table, jobs_num)
    _, _, machines_time_var, energy_var, energy = machines_table(data_table, machines_num)
    output = []
    for func in func_name:
        if func == "makespan":
            output.append(max_time)
        elif func == "energy":
            output.append(energy)
        elif func == "jobs_time_var":
            output.append(jobs_time_var)
        elif func == "machines_time_var":
            output.append(machines_time_var)
        elif func == "energy_var":
            output.append(energy_var)
        else:
            raise ValueError('func_name must be "makespan" or "energy"')
    return output
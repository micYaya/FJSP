import random
import numpy as np

# pymoo 核心库
from pymoo.core.problem import Problem
from pymoo.core.sampling import Sampling
from pymoo.core.crossover import Crossover
from pymoo.core.mutation import Mutation

from utils import initialize_population, multi_function


# 假设您有一个函数来计算这些索引信息
def calculate_op_indices(jobs_num, jobs_data):
    operations_num = [len(job) for job in jobs_data]
    ma_start_indices = [0] * (jobs_num + 1)
    for i in range(jobs_num):
        ma_start_indices[i + 1] = ma_start_indices[i] + operations_num[i]
    return operations_num, ma_start_indices


# --- 步骤 2.1: 定义问题 (Problem) ---
class FJSPProblem(Problem):
    def __init__(self, jobs_num, machines_num, jobs_data, objectives):
        super().__init__(n_var=1, n_obj=len(objectives), n_constr=0, vtype=object)
        self.jobs_num = jobs_num
        self.machines_num = machines_num
        self.jobs_data = jobs_data
        self.objectives = objectives

        # --- 优化点：在这里预计算并存储静态信息 ---
        self.operations_num, self.ma_start_indices = calculate_op_indices(jobs_num, jobs_data)

        # 创建一个“反向查找表”，用于快速从ma的位置找到对应的(工件, 工序)
        self.ma_op_lookup = [None] * self.ma_start_indices[-1]
        for j_idx in range(jobs_num):
            for o_idx in range(self.operations_num[j_idx]):
                ma_pos = self.ma_start_indices[j_idx] + o_idx
                self.ma_op_lookup[ma_pos] = (j_idx, o_idx)

    def _evaluate(self, x, out, *args, **kwargs):
        all_objectives = []
        # x 是一个 (pop_size, 1) 的数组, 每个元素是我们的染色体字典
        for i in range(x.shape[0]):
            individual = x[i, 0]
            obj_values = multi_function(individual, self.jobs_num, self.machines_num, self.jobs_data, self.objectives)

            all_objectives.append(obj_values)

        out["F"] = np.array(all_objectives)


# --- 步骤 2.2: 自定义初始化 (Sampling) ---
class FJSP_Sampling(Sampling):
    def __init__(self, jobs_num, machines_num, jobs_data, strategy_rate):
        super().__init__()
        self.jobs_num = jobs_num
        self.machines_num = machines_num
        self.jobs_data = jobs_data
        self.strategy_rate = strategy_rate

    def _do(self, problem, n_samples, **kwargs):
        # 使用您提供的函数初始化种群
        population = initialize_population(self.jobs_num, self.machines_num, self.jobs_data, self.strategy_rate)
        # pymoo需要返回一个(n_samples, n_var)的numpy数组, 因为n_var=1且vtype=object, 所以是(n_samples, 1)
        return np.array(population).reshape(-1, 1)


# --- 步骤 2.3: 自定义交叉 (Crossover) ---
class FJSP_Crossover(Crossover):
    def __init__(self):
        # 定义父代个体为2, 子代个体为2
        super().__init__(n_parents=2, n_offsprings=2)

    def _do(self, problem, X, **kwargs):
        _, n_matings, n_var = X.shape
        Y = np.full_like(X, None, dtype=object)

        for k in range(n_matings):
            p1, p2 = X[0, k, 0], X[1, k, 0]  # 父代个体

            # 复制以防修改原始父代
            off1, off2 = {'ma': p1['ma'][:], 'os': p1['os'][:]}, {'ma': p2['ma'][:], 'os': p2['os'][:]}

            # 对 OS 部分执行 POX 交叉
            jobs_num = problem.jobs_num
            job_set1 = set(random.sample(range(jobs_num), k=random.randint(1, jobs_num - 1)))

            # 为子代1生成os
            p1_os, p2_os = off1['os'][:], off2['os'][:]
            off1['os'] = [gene for gene in p1_os if gene in job_set1]
            p2_genes_to_add = [gene for gene in p2_os if gene not in job_set1]
            off1['os'].extend(p2_genes_to_add)

            # 为子代2生成os (反向)
            job_set2 = set(range(jobs_num)) - job_set1
            off2['os'] = [gene for gene in p2_os if gene in job_set2]
            p1_genes_to_add = [gene for gene in p1_os if gene not in job_set2]
            off2['os'].extend(p1_genes_to_add)

            # 对 MA 部分执行两点交叉
            ma_len = len(off1['ma'])
            start, end = sorted(random.sample(range(ma_len), 2))
            off1['ma'][start:end], off2['ma'][start:end] = off2['ma'][start:end], off1['ma'][start:end]

            Y[0, k, 0], Y[1, k, 0] = off1, off2

        return Y


# --- 步骤 2.4: 自定义变异 (Mutation) ---
class FJSP_Mutation(Mutation):
    def __init__(self, prob=0.2):
        super().__init__()
        self.prob = prob

    def _do(self, problem, X, **kwargs):
        for i in range(len(X)):
            if random.random() < self.prob:
                individual = X[i, 0]

                # OS 变异：随机交换两个位置
                os_part = individual['os']
                idx1, idx2 = random.sample(range(len(os_part)), 2)
                os_part[idx1], os_part[idx2] = os_part[idx2], os_part[idx1]

                # --- 优化的MA部分变异 ---
                ma_part = individual['ma']
                op_to_mutate = random.randint(0, len(ma_part) - 1)

                # 直接使用预计算的查找表，O(1)复杂度，替代了原有的循环
                job_idx, op_idx = problem.ma_op_lookup[op_to_mutate]

                num_available_machines = len(problem.jobs_data[job_idx][op_idx])
                if num_available_machines > 1:
                    new_machine_idx = random.randint(0, num_available_machines - 1)
                    ma_part[op_to_mutate] = new_machine_idx
        return X

from pymoo.core.duplicate import DuplicateElimination


class MyDuplicateElimination(DuplicateElimination):

    def _do(self, pop, *args, **kwargs):

        # 将每个个体（字典）转换为一个可哈希的格式（元组）
        # 因为列表不能被哈希，所以我们将 'ma' 和 'os' 列表转换为元组
        # (tuple([1,2]), tuple([3,4])) 是可哈希的
        # ({'ma':[...], 'os':[...]} 是不可哈希的)

        hashes = [(tuple(ind['ma']), tuple(ind['os'])) for ind in pop.get("X").flatten()]

        # 使用 set 来高效地找到重复项
        seen = set()
        is_duplicate = np.full(len(hashes), False)

        for i, h in enumerate(hashes):
            if h in seen:
                is_duplicate[i] = True
            else:
                seen.add(h)

        # 返回一个布尔数组，True 代表该位置的个体是重复的
        return is_duplicate
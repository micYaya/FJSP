from utils import *
import time
from optimization import *

optimization = {
    'GA': run_genetic_algorithm,
    'GA+TS': run_ga_ts_hybrid,
    'ABC': run_abc_algorithm,
    'TS': run_tabu_search,
}

if __name__ == '__main__':
    # 1.基础设置
    file_path = "dataset/Mk01.txt"  # 文件地址
    max_iterations = 100  # 迭代轮次
    strategy_rate = [20, 10, 20] # 种群大小
    run_mode = "multiple"  # 单次运行"single"或多次运行"multiple"
    run_num = 10  # 多次运行时，独立运行的次数
    model_name = 'GA+TS'  # 模型选择：GA，TS，ABC，GA+TS
    function = "makespan"  # 目标优化：makespan，energy，jobs_time_var，machines_time_var，energy_var


    # 2.加载数据
    jobs_num, machines_num, jobs_data = read_fjsp_data_from_txt(file_path)
    print(f"工件：{jobs_num}，机器：{machines_num}")

    # 3.运行模型
    if run_mode == "single":
        print(f"{model_name}单次运行")
        start_time = time.time()
        best_solution, best_fitness, convergence = optimization[model_name](
            jobs_num, machines_num, jobs_data, strategy_rate, max_iterations, function)
        end_time = time.time()

        print("\n单次运行结果")
        print(f"最优解适应值：{best_fitness:.2f}")
        print(f"总运行时间：{end_time - start_time:.2f} 秒")
        print(f"最优解OS编码：{best_solution['os']}")
        print(f"最优解MA编码：{best_solution['ma']}")
        plot_convergence_curve(convergence, model_name)
        final_results = decode_chromosome(best_solution, jobs_num, machines_num, jobs_data)
        plot_gantt_chart(final_results, jobs_num, model_name)

    elif run_mode == "multiple":
        print(f"{model_name}多次运行模式（共{run_num}次）")
        all_results = []
        start_total_time = time.time()
        for i in range(run_num):
            print(f"开始第{i + 1}/{run_num}次运行")
            _, best_fitness, _ = optimization[model_name](
                jobs_num, machines_num, jobs_data, strategy_rate, max_iterations, function)
            all_results.append(best_fitness)
            print(f"完成! 本次最优适应度：{best_fitness:.2f}")
        end_total_time = time.time()

        print("\n多次运行统计结果")
        print(f"运行{run_num}次后的统计数据:")
        print(f"最佳值Best：{np.min(all_results):.2f}")
        print(f"最差值Worst：{np.max(all_results):.2f}")
        print(f"平均值Mean：{np.mean(all_results):.2f}")
        print(f"标准差Std：{np.std(all_results):.2f}")
        print(f"总耗时：{end_total_time - start_total_time:.2f}秒，平均：{(end_total_time - start_total_time) / run_num:.2f}秒")
        plot_box_plot(all_results, model_name, run_num)

    else:
        print("错误：无效的 run_num。请选择 'single' 或 'multiple'。")
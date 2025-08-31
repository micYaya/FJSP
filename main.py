from utils import *
from utils.PlotGraph import OBJECTIVE_NAMES
import time
from optimization import *
import os
import glob
import pandas as pd

optimization = {
    'GA': run_genetic_algorithm,
    'GA+TS': run_ga_ts_hybrid,
    'ABC': run_abc_algorithm,
    'TS': run_tabu_search,
}

def run_batch_experiments():
    """批量实验函数"""
    # 实验配置
    max_iterations = 200  # 统一设置为200次迭代
    strategy_rate = [20, 10, 20]  # 种群大小
    
    # 获取所有数据集文件
    dataset_files = glob.glob("dataset/*.txt")
    if not dataset_files:
        print("错误：未找到数据集文件")
        return
    
    # 算法和目标函数列表
    algorithms = ['GA', 'GA+TS', 'ABC', 'TS']
    objectives = ['makespan', 'energy', 'jobs_time_var', 'machines_time_var', 'energy_var']
    
    # 创建结果保存目录
    os.makedirs("results", exist_ok=True)
    os.makedirs("results/comparison_charts", exist_ok=True)
    os.makedirs("results/statistics", exist_ok=True)
    os.makedirs("results/fitness_values", exist_ok=True)
    
    # 存储所有实验结果
    all_experiment_results = []
    
    print(f"开始批量实验:")
    print(f"数据集数量: {len(dataset_files)}")
    print(f"算法数量: {len(algorithms)}")
    print(f"目标函数数量: {len(objectives)}")
    print(f"总实验组合: {len(dataset_files) * len(objectives)}")
    print("-" * 50)
    
    experiment_count = 0
    total_experiments = len(dataset_files) * len(objectives)
    
    for dataset_file in dataset_files:
        dataset_name = os.path.basename(dataset_file).replace('.txt', '')
        print(f"\n处理数据集: {dataset_name}")
        
        # 加载数据
        jobs_num, machines_num, jobs_data = read_fjsp_data_from_txt(dataset_file)
        print(f"工件数: {jobs_num}, 机器数: {machines_num}")
        
        for objective in objectives:
            experiment_count += 1
            objective_chinese = OBJECTIVE_NAMES.get(objective, objective)
            print(f"\n[{experiment_count}/{total_experiments}] 运行: {dataset_name} - {objective_chinese}")
            
            # 存储当前数据集+目标函数的所有算法收敛数据和最优适应度值
            convergence_data_dict = {}
            fitness_values_dict = {}
            
            for algorithm in algorithms:
                print(f"  运行算法: {algorithm}...", end="")
                
                start_time = time.time()
                best_solution, best_fitness, convergence = optimization[algorithm](
                    jobs_num, machines_num, jobs_data, strategy_rate, max_iterations, objective)
                end_time = time.time()
                
                # 保存收敛数据和最优适应度值
                convergence_data_dict[algorithm] = convergence
                fitness_values_dict[algorithm] = best_fitness
                
                # 保存实验结果
                experiment_result = {
                    'dataset': dataset_name,
                    'algorithm': algorithm,
                    'objective': objective,
                    'objective_chinese': objective_chinese,
                    'jobs_num': jobs_num,
                    'machines_num': machines_num,
                    'best_fitness': best_fitness,
                    'iterations': max_iterations,
                    'runtime': end_time - start_time
                }
                all_experiment_results.append(experiment_result)
                
                print(f" 适应度: {best_fitness:.2f}")
            
            # 生成算法对比图
            chart_filename = f"{dataset_name}_{objective_chinese}_algorithms_comparison.png"
            chart_path = os.path.join("results/comparison_charts", chart_filename)
            plot_algorithms_comparison(convergence_data_dict, dataset_name, objective, chart_path)
            
            # 保存最优适应度值到文件
            fitness_filename = f"{dataset_name}_{objective_chinese}_fitness_values.txt"
            fitness_path = os.path.join("results/fitness_values", fitness_filename)
            save_fitness_values(fitness_values_dict, dataset_name, objective_chinese, fitness_path)
            
            print(f"  对比图已保存: {chart_filename}")
            print(f"  适应度值已保存: {fitness_filename}")
    
    # 保存所有实验结果到CSV
    results_df = pd.DataFrame(all_experiment_results)
    results_csv_path = "results/all_experiment_results.csv"
    results_df.to_csv(results_csv_path, index=False, encoding='utf-8-sig')
    
    # 生成总结报告
    generate_summary_report(results_df)
    
    print(f"\n实验完成！")
    print(f"结果已保存到: {results_csv_path}")
    print(f"算法对比图保存在: results/comparison_charts/")
    print(f"适应度值保存在: results/fitness_values/")
    print(f"统计报告保存在: results/statistics/")

def save_fitness_values(fitness_values_dict: dict, dataset_name: str, objective_chinese: str, save_path: str):
    """保存最优适应度值到文件"""
    with open(save_path, 'w', encoding='utf-8') as f:
        f.write(f"数据集: {dataset_name}\n")
        f.write(f"目标函数: {objective_chinese}\n")
        f.write("=" * 50 + "\n")
        f.write("算法\t\t最优适应度值\n")
        f.write("-" * 30 + "\n")
        
        # 按算法顺序输出
        algorithms = ['GA', 'GA+TS', 'ABC', 'TS']
        for algorithm in algorithms:
            if algorithm in fitness_values_dict:
                f.write(f"{algorithm}\t\t{fitness_values_dict[algorithm]:.4f}\n")
        
        f.write("-" * 30 + "\n")
        
        # 找出最佳算法
        best_algorithm = min(fitness_values_dict.items(), key=lambda x: x[1])
        f.write(f"最佳算法: {best_algorithm[0]} (适应度值: {best_algorithm[1]:.4f})\n")

def save_convergence_curve(convergence_data, title, save_path):
    """保存收敛曲线图"""
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    
    plt.figure(figsize=(10, 6))
    plt.plot(convergence_data, linewidth=2)
    plt.title(title)
    plt.xlabel('迭代次数')
    plt.ylabel('适应度值')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()

def generate_summary_report(results_df):
    """生成总结报告"""
    # 按数据集统计最佳算法
    summary_by_dataset = []
    for dataset in results_df['dataset'].unique():
        dataset_data = results_df[results_df['dataset'] == dataset]
        for objective in results_df['objective'].unique():
            obj_data = dataset_data[dataset_data['objective'] == objective]
            if not obj_data.empty:
                best_row = obj_data.loc[obj_data['best_fitness'].idxmin()]
                summary_by_dataset.append({
                    'dataset': dataset,
                    'objective': objective,
                    'best_algorithm': best_row['algorithm'],
                    'best_value': best_row['best_fitness'],
                    'jobs_num': best_row['jobs_num'],
                    'machines_num': best_row['machines_num']
                })
    
    summary_df = pd.DataFrame(summary_by_dataset)
    summary_path = "results/statistics/best_algorithms_summary.csv"
    summary_df.to_csv(summary_path, index=False, encoding='utf-8-sig')
    
    # 算法整体性能统计
    algorithm_performance = results_df.groupby(['algorithm', 'objective']).agg({
        'best_fitness': ['mean', 'std', 'min'],
        'runtime': ['mean', 'std']
    }).round(2)
    
    performance_path = "results/statistics/algorithm_performance.csv"
    algorithm_performance.to_csv(performance_path, encoding='utf-8-sig')
    
    print(f"总结报告已生成:")
    print(f"  最佳算法统计: {summary_path}")
    print(f"  算法性能统计: {performance_path}")

if __name__ == '__main__':
    # 原有的单次实验模式（保持不变）
    single_experiment_mode = False  # 设置为True进行单次实验，False进行批量实验
    
    if single_experiment_mode:
        file_path = "dataset/Mk01.txt"  # 文件地址
        max_iterations = 100  # 迭代轮次
        strategy_rate = [20, 10, 20] # 种群大小
        run_mode = "multiple"  # 单次运行"single"或多次运行"multiple"
        run_num = 10  # 多次运行时，独立运行的次数
        model_name = 'GA+TS'  # 模型选择：GA，TS，ABC，GA+TS
        function = "makespan"  # 目标优化：makespan，energy，jobs_time_var，machines_time_var，energy_var

        jobs_num, machines_num, jobs_data = read_fjsp_data_from_txt(file_path)
        print(f"工件：{jobs_num}，机器：{machines_num}")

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
    
    else:
        # 批量实验模式
        run_batch_experiments()
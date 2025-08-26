
# README 文件

## 环境配置

在开始使用前，您需要安装一些必要的依赖库：

```bash
pip install numpy matplotlib pandas
```

如果需要其他库，会根据提示安装。

## 使用手册

1. 打开 `main.py` 文件。
2. 定位到 `if __name__ == '__main__':` 开始的部分，调整以下参数：

- `file_path`：数据文件路径。
- `max_iterations`：迭代次数。
- `strategy_rate`：种群大小，包含三种初始化方式：
  - 随机选择
  - 局部选择
  - 全局选择
  格式示例：[20, 10, 30]。

- `run_mode`：运行模式：
  - `single`：单次运行，输出结果包括最优适应值、总运行时间、最优解等。
  - `multiple`：多次运行，输出包括最优适应值、最差适应值、平均适应值等。

- `run_num`：如果是多次运行，表示独立运行的次数。
- `model_name`：选择的优化模型，支持GA，TS，ABC，GA+TS。
- `function`：优化目标选择：
  - `makespan`：最终完成时刻。
  - `energy`：机器总能耗。
  - `jobs_time_var`：工件完成时刻方差。
  - `machines_time_var`：机器完成时刻方差。
  - `energy_var`：机器工作时长方差。

调整这些参数后，即可运行程序并获得优化结果。

## 文件说明

- `dataset`：包含10个数据集。
- `optimization`：4个单目标优化模型（GA，TS，ABC，GA+TS）和2个多目标优化模型。
- `utils`：工具模块，包含以下文件：
  - `DecodeChromosome.py`：解码基因染色体。
  - `Function.py`：提供优化函数接口。
  - `InitializePopulation.py`：初始化种群。
  - `LoadData.py`：读取数据文件。
  - `PlotGraph.py`：绘制甘特图、迭代图和箱型图。

## 数据格式说明

使用 `LoadData.py` 读取的数据格式如下（以 `MK01.txt` 为例）：

```
[[(1, 5), (3, 4)], [(5, 3), (3, 5), (2, 1)], [(3, 4), (6, 2)], [(6, 5), (2, 6), (1, 1)], [(3, 1)], [(6, 6), (3, 6), (4, 3)]]
```

每一行表示一个工件，每个工序可以在多个机器上进行加工，所需时间也有所不同。

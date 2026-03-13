### 概述

本说明文档描述在现有 NeuroSim 框架基础上进行的两类功能扩展与约束：

- **模拟–数字混合存算阵列的支持**：在同一系统内同时存在模拟阵列（如 RRAM）和数字阵列（如 SRAM），并且可以在仿真前配置两类阵列的规模与数量。
- **多 bit 权重的位切片映射策略**：将多 bit 权重按位平面(bit-plane)切分到多个 subarray 中，每个 subarray 仅存放同一位的权重；同一位平面的多个 subarray 在物理上尽量聚集到同一个 PE（或尽量少的 PE）中。

---

## 一、目标与约束

### 1.1 功能目标

- **混合阵列评估**  
  - 在单个芯片模型中同时建模：
    - **模拟阵列**（如 RRAM / FeFET / nvCap）  
    - **数字阵列**（如 SRAM-based CIM）
  - 允许用户在运行前配置：
    - 不同类型阵列的**数量**（每层或全局）
    - 每类阵列的**子阵列尺寸**（如 128×128 等）
    - 每类阵列在 **Tile / PE / SubArray 层级**的分布方式
  - 在评估时，分别统计并汇总：
    - 面积 Area（Array / ADC / Accum / Other / IC 分解）
    - 能耗 Energy（Dynamic / Leakage 分层）
    - 延迟 Latency（核心阵列、缓冲、总线等分解）
    - 并提供按“模拟部分 / 数字部分 / 总体”的对比。

- **多 bit 权重位切片映射**  
  - 对于一个 N bit 权重 \(w\)，按位展开为 \([w_0, w_1, ..., w_{N-1}]\) 的 bit-plane。
  - **每个 subarray 只存放某一位的权重**，例如：
    - 某组 subarray 专门存放所有权重的第 0 位 bit-plane；
    - 另一组 subarray 专门存放第 1 位 bit-plane，依此类推。
  - 对于某一层或某一组权重的同一位 bit-plane：
    - 如果容量要求导致需要多个 subarray（例如 5 个 subarray 才能容纳所有第 0 位），则尽量让这 5 个 subarray **集中映射到同一个 PE 下**；
    - 若单个 PE 容量不足，再按规则扩展到最少数量的 PE。

### 1.2 设计约束

- 保持对现有单一阵列类型配置的**兼容性**：
  - 用户若只选择模拟或只选择数字阵列，映射应退化为原有行为（或其自然子集）。
- 不改变高层网络语义：
  - 逻辑上的矩阵维度、卷积/全连接运算结果与原量化模型保持一致；
  - 改变的只是**权重和输入在物理阵列中的布局及分配策略**。

---

## 二、系统架构扩展：混合模拟–数字阵列

### 2.1 阵列类型与资源池

- 在芯片内部引入两类阵列资源池：

  - **模拟阵列池（Analog Array Pool）**
    - 对应 `memcelltype = RRAM / FeFET / nvCap` 等。
    - 特点：模拟计算（电导乘电压），需要 ADC、多级放大器、多电平存储等。
  - **数字阵列池（Digital Array Pool）**
    - 对应 `memcelltype = SRAM` 等。
    - 特点：数字读写，通过数字乘加逻辑实现 MAC。

- 每类阵列池可以包含若干 Tile / PE / SubArray：
  - 模拟 Tile / 模拟 PE / 模拟 subarray
  - 数字 Tile / 数字 PE / 数字 subarray

### 2.2 配置参数（概念层面）

可在配置文件或命令行中增加以下抽象参数（示意）：

- **阵列类型与数量**
  - `analog_array_count_per_layer[l]`：第 l 层使用的模拟阵列数量（或 Tile/PE 数量）
  - `digital_array_count_per_layer[l]`：第 l 层使用的数字阵列数量
  - 或按资源池总量限制：`total_analog_arrays`, `total_digital_arrays`，再由调度器按层分配。

- **子阵列尺寸**
  - `analog_subarray_size = [R_a, C_a]`
  - `digital_subarray_size = [R_d, C_d]`
  - 可选与现有 `numRowSubArray, numColSubArray` 兼容，或分别为两类型阵列设置不同尺寸。

- **层级映射策略**
  - `layer_array_type[l]`：该层权重优先使用模拟 / 数字 / 混合
    - 例如：`analog_only`, `digital_only`, `mixed_priority_analog`, `mixed_priority_digital`
  - 混合模式下，可进一步指定：
    - 哪部分通道/bit-plane 用模拟（如高权重位用数字、低权重位用模拟，或反之）；
    - 哪部分输出通道映射到模拟阵列，哪部分映射到数字阵列。

### 2.3 PPA 统计拆分

- **分别对两类阵列统计**：
  - `Area_analog`, `Energy_analog`, `Latency_analog`
  - `Area_digital`, `Energy_digital`, `Latency_digital`
- 并给出整体统计：
  - `Area_total = Area_analog + Area_digital`
  - `Energy_total = Energy_analog + Energy_digital`
  - `Latency_total` 依据流水/串行模式综合。

---

## 三、多 bit 权重的位切片映射策略

### 3.1 逻辑数据形式

以某层权重矩阵为例：

- 逻辑矩阵（以卷积层为例）：
  - `W_logic` 形状：`[rows_logic, cols_logic]`
    - `rows_logic = in_channels × k_h × k_w`
    - `cols_logic = out_channels`
- 每个逻辑权重 `W_logic[i, j]` 为 N bit 定点数，例如 `synapseBit = N`。

### 3.2 位平面展开（Bit-plane Decomposition）

- 将每个权重 `W_logic[i, j]` 用 N 个 bit 表示：
  \[
  W_logic[i, j] = \sum_{b=0}^{N-1} w_b[i, j] \cdot 2^b
  \]
- 对应生成 N 个二维 bit-plane：
  - `Plane_b[i, j] = w_b[i, j]`，其中 \(b ∈ [0, N-1]\)。

- 若物理单元为 `cellBit` 位（例如每个单元 1 bit 或多 bit），可以视作：
  - 逻辑上先对权重做 bit-plane 切分；
  - 再根据 `cellBit` 决定一个 bit-plane 是否需要在物理上进一步用多个单元表示。

### 3.3 SubArray 级别的映射规则

**核心约束：**

- **一个 SubArray 只存放某一位平面的权重**：
  - 给定层 l、权重矩阵的第 b 位 plane：`Plane_b`；
  - 将 `Plane_b` 在物理维度上划分成若干块；
  - 每一块被映射到某个 subarray（大小如 `R_sub × C_sub`）；
  - 该 subarray 内的每个单元对应 `Plane_b` 中的某个 `(i, j)` 元素；
  - 同一个 subarray 中不混入其他位平面（如 b=1,2,...）。

**映射流程概述：**

1. 对于每个 bit-plane `Plane_b`：
   - 将其视为一个 2D 权重矩阵；
   - 按行列切块成若干 `sub-matrix`，尺寸不超过 `subarray_size`。
2. 对每个 `sub-matrix`：
   - 分配一个 subarray；
   - 在该 subarray 内，以行优先或列优先的方式布置这一 bit-plane 的片段。

### 3.4 PE 级聚类策略（同位平面聚集）

**目标：** 某一层的某一位平面（例如第 0 位）需要若干个 subarray 才能容纳所有权重数据时，尽量将这些 subarray **集中放在同一个 PE** 中。

策略示意：

- 对于层 l、bit-plane b：
  - 计算存储该 plane 所需的 subarray 数量 `K_b`；
  - 为 `Plane_b` 分配 PE：
    - 若某 PE 的 subarray 容量足够容纳 `K_b`：
      - 将这 `K_b` 个 subarray 全部分配给同一个 PE；
    - 若单 PE 容量不足：
      - 按“尽量少的 PE 数量”的原则，将 `Plane_b` 在多个 PE 中连续分块；
      - 优先填满一个 PE 中的 subarray，再扩展到下一个，以保持物理聚类。

- 不同 bit-plane 之间可以：
  - 映射到相同 PE（交错布置不同位的 subarray），或
  - 按需要将高权重位 plane 放在更“优质”的阵列（如数字阵列），低权重位放在模拟阵列。

### 3.5 计算与累加

- 每个 subarray 负责一个 bit-plane 的部分权重与对应输入的乘加：
  - 输出为该 bit-plane 的偏置部分和（经 ADC 或数字累加单元）。
- 同一输出神经元的最终结果：
  - 需要对同一位置各 bit-plane 输出按位权重 \(2^b\) 加权并累加；
  - 此加权过程在 PE 内或 Tile / 全局级的加法树/移位加结构中实现。

---

## 四、配置接口与使用方式（概念）

### 4.1 新增/扩展参数（示意）

- **位切片模式**  
  - `bit_slice_mapping_mode`：
    - `none`：保持现有“多 bit 同行多列”映射；
    - `per_plane_per_subarray`：启用“单 subarray 单 bit-plane”模式。

- **bit-plane 分配策略**
  - `bit_plane_priority[l][b]`：
    - 指定第 l 层第 b 位倾向映射到模拟阵列或数字阵列；
    - 例如 `analog`, `digital`, `auto`。
  - `bit_slice_threshold[l]`：
    - 逐层位编号阈值（位编号从 LSB=0 计）；
    - `b >= bit_slice_threshold[l]` 的位平面映射到数字阵列；
    - `b < bit_slice_threshold[l]` 的位平面映射到模拟阵列。
  - `max_subarrays_per_pe_for_plane`：
    - 限制单个 PE 内为某一 plane 分配的最大 subarray 数量，用于控制布局与路由复杂度。

- **混合阵列选择**
  - `layer_array_type[l]` 与 `analog/digital_subarray_size` 等，参考第二部分。

### 4.2 兼容性与退化行为

- 若用户关闭位切片（`bit_slice_mapping_mode = none`）：
  - 系统回退到原始映射方式。
- 若芯片上仅配置一种阵列类型（仅模拟或仅数字）：
  - 混合阵列相关逻辑退化为单阵列评估；
  - 位切片映射仍然可以在这一种阵列类型内部进行。

---

## 五、小结

- **混合模拟–数字阵列部分**：在同一 NeuroSim 芯片模型中引入两类阵列资源池（模拟与数字），通过配置每层的阵列类型、数量和子阵列尺寸，实现对混合存算架构的 PPA 评估与对比。
- **多 bit 位切片映射部分**：对每个权重按位平面展开，使每个 subarray 专门承载某一位的权重；同一位平面的多个 subarray 尽可能聚集到同一个 PE 内，便于局部累加和降低跨 PE 通信开销。

这两部分结合后，框架可以支持：  
- 不同 bit-plane 分别映射到不同类型的阵列（如高位用 SRAM、低位用 RRAM）；  
- 同时精确统计这种位切片 + 混合阵列架构在面积、能耗和延迟上的影响。

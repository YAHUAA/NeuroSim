# 位平面映射方案（模拟/数字拆分，PE 级 shift-add）

本文汇总当前修改方案，并细化到“模块级修改清单 + 评估公式 + 参数定义”。
本方案遵循以下已确认规则：

- 位阈值规则：b <= threshold -> analog，b > threshold -> digital
- 每个 subarray 仅存放一个 bit-plane
- shift-add 在 PE 级执行（不在 subarray 内执行）

-------------------------------------------------------------------------------

## 1) 目标与范围

- 支持单芯片内模拟/数字混合阵列
- 实现严格的 bit-plane 映射（一 plane 一 subarray）
- 采用 PE 级 plane shift-add 与 plane 聚合
- 输出 analog / digital / combined 的 PPA 指标
- 兼容关闭 bit-plane 模式时的原有行为

-------------------------------------------------------------------------------

## 2) 关键规则与假设

- plane 编号 b：LSB=0，MSB=synapseBit-1
- 映射规则：b <= threshold -> analog，b > threshold -> digital
- threshold = -1（或缺失）时，全部 plane 使用默认 memcelltype
- 每个 subarray 仅存放一个 plane（不允许混合 plane）
- 权重 plane 的移位（<< b）在 PE 级执行一次
- subarray 内的 shiftAddWeight 在 bit-plane 模式下禁用
- 输入 shift 处理策略：
  - 若 input 为 bit-serial，则保留 input 端 shift 逻辑
  - 若 input 为 bit-parallel，可移入 PE 级聚合

-------------------------------------------------------------------------------

## 3) 数据模型扩展（概念层）

### 3.1 PlaneSpec（由每层 netStructure 生成）

字段：
- layerId
- planeId b
- arrayType（analog 或 digital）
- rows = inC * kH * kW * numRowPerSynapse
- cols = outC * numColPerSynapsePlane
- planeWeight = 2^b

说明：
- bit-plane 模式下 numColPerSynapsePlane = 1
- 权重位值映射沿用当前量化整数映射方式

-------------------------------------------------------------------------------

## 4) 映射流程（Layer -> Plane -> SubArray -> PE -> Tile -> Chip）

1. Layer -> Plane 列表
   - 每层 N-bit 权重拆分为 N 个 plane
   - 按阈值规则分配 arrayType

2. Plane -> SubArray
   - 每 plane 按 subarray 尺寸分块
   - 同一 plane 的 subarray 尽量集中到最少 PE

3. PE 级聚合
   - 同 plane subarray 先聚合为 plane partial sum
   - PE 内执行 PlaneShiftAdd：planeSum << b

4. Tile 级聚合
   - 汇总 Tile 内所有 PE 的 plane-shifted 输出

5. Chip 级聚合
   - analog tile 与 digital tile 各自产出部分和
   - HybridAccumulator 做 analog + digital 加总

-------------------------------------------------------------------------------

## 5) 模块级修改清单（不改代码）

### 5.1 Param.h / Param.cpp
新增或扩展参数：
- bitPlaneMappingMode: {none, per_plane}，默认 none
- bitSliceThresholdPerLayer: vector<int>
  - 规则：b <= threshold -> analog，b > threshold -> digital
  - -1 表示全部使用默认 memcelltype
- analogMemcellType, digitalMemcellType
- analogNumRowSubArray, analogNumColSubArray
- digitalNumRowSubArray, digitalNumColSubArray
- numPlaneShiftUnitsPerPE（默认 1）
- planeShiftReuseMode: {dedicated, time_multiplexed}
- maxSubarraysPerPEForPlane（可选，用于聚类上限）

### 5.2 main.cpp
- 从 netStructure 读取 bitSliceThresholdPerLayer
- 开启 bitPlaneMappingMode 并构建 analog/digital plane 规则
- 将 plane-aware 信息传递到 Chip / Tile / PE

### 5.3 Chip.cpp
- 支持 plane-aware 资源统计
- 模拟/数字 tile 资源池区分
- 新增 HybridAccumulator（analog + digital 汇总）
- 输出 analog / digital / combined PPA

### 5.4 Tile.cpp
- plane-aware floorplan 与 subarray 归并
- PE 级 PlaneShiftAdd 计入面积/能耗/延迟
- Tile 内 plane-shifted 输出聚合

### 5.5 ProcessingUnit.cpp
- plane 聚类到最少 PE
- plane 局部累加
- PE 级 PlaneShiftAdd 与复用调度

### 5.6 SubArray.cpp
- bit-plane 模式标志
- 禁用 shiftAddWeight 和 plane 混合逻辑
- 保留阵列能耗/延迟建模，但按 1-bit plane 解释

### 5.7 新模块：PlaneShiftAdd
- PE 级 shift + add 专用模块
- 可复用 BitShifter + AdderTree 的评估逻辑

-------------------------------------------------------------------------------

## 6) 评估公式（概念层）

### 6.1 Plane 分解
- plane 数量 = synapseBit
- 每 plane：
  - arrayType = analog if b <= threshold else digital
  - rows = inC * kH * kW * numRowPerSynapse
  - cols = outC * numColPerSynapsePlane

### 6.2 subarray 数量
- subarrays_per_plane = ceil(rows / subRows) * ceil(cols / subCols)

### 6.3 PE 级 plane 聚合
- planeSum = 同 plane subarray 输出求和

### 6.4 PE 级 PlaneShiftAdd
定义：
- BW = planeSum 位宽
- M = numPlaneShiftUnitsPerPE
- P = numPlanesLocal
- reuseFactor = ceil(P / M)，仅在 time_multiplexed

延迟（单 plane）：
- t_shift = t_shift_base(BW)
- t_shift_effective = t_shift * reuseFactor

能耗（单 plane）：
- E_shift = E_shift_base(BW) * numOperations

面积：
- A_shift = k_area * BW * M

### 6.5 Tile 级聚合
- tileSum = 该 tile 内所有 PE 的 plane-shifted 输出求和

### 6.6 Chip 级聚合
- analogSum = analog tiles 求和
- digitalSum = digital tiles 求和
- totalSum = analogSum + digitalSum

延迟（逐层）：
- layerLatency = max(analogLayerLatency, digitalLayerLatency)

能耗（逐层）：
- layerEnergy = analogLayerEnergy + digitalLayerEnergy

泄漏能耗（逐层）：
- layerLeakageEnergy = layerLeakagePower * layerLatency

流水线模式：
- systemClock = max(layerLatency)
- leakage 计算沿用原 pipeline 公式，但 analog/digital 泄漏需先合并

-------------------------------------------------------------------------------

## 7) 参数定义（建议）

- bitPlaneMappingMode
  - none: 保持原始映射
  - per_plane: 启用 plane-only 映射

- bitSliceThresholdPerLayer（vector<int>）
  - b <= threshold -> analog
  - b > threshold -> digital
  - -1 表示全部使用默认 memcelltype

- analogMemcellType, digitalMemcellType
  - 1: SRAM，2: RRAM，3: FeFET，4: nvCap

- analogNumRowSubArray, analogNumColSubArray
- digitalNumRowSubArray, digitalNumColSubArray

- numPlaneShiftUnitsPerPE
  - PE 内 plane shift 单元数量

- planeShiftReuseMode
  - dedicated: 每 plane 独占（无复用）
  - time_multiplexed: 多 plane 复用（延迟按 reuseFactor 放大）

- maxSubarraysPerPEForPlane（可选）
  - 限制单 PE 处理的 plane subarray 数量

-------------------------------------------------------------------------------

## 8) 待你确认的开放点

- PlaneShiftAdd 的评估公式是否复用 BitShifter + AdderTree 的实现
- 输入 shift 是否需要迁移到 PE 级（取决于 input 编码模式）
- analog/digital 汇总在 Tile 级还是 Chip 级（目前默认 Chip 级）


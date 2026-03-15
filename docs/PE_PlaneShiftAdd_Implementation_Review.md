# PE 级 PlaneShiftAdd 能耗与延时计算实现说明

本文档详细说明 `ProcessingUnit.cpp` 中 bit-plane 模式下 PE 级 PlaneShiftAdd（planeSum << b）的能耗与延时计算实现，供审查使用。

---

## 1. 设计背景与数据流

### 1.1 设计文档依据

根据 `docs/BitPlane_Mapping_Plan.md`：

- **PE 级聚合**：同 plane subarray 先聚合为 plane partial sum
- **PE 内执行 PlaneShiftAdd**：planeSum << b（按 bit-plane 索引 b 左移）
- **bit-plane 模式**：不经过 adderTree，仅执行 PlaneShiftAdd

### 1.2 数据流顺序

```
SubArray 输出（各列 partial sum）
        ↓
  [bit-plane 模式：跳过 adderTree]
        ↓
  PlaneShiftAdd：BitShifter + planeShiftAdder
  - BitShifter：实现 shift（planeSum << b）的移位寄存器
  - planeShiftAdder：实现 shift-add 中的加法/累加
        ↓
  PE 输出（plane-shifted 结果）
```

**注意**：当前实现中，PlaneShiftAdd 由 BitShifter 与 AdderTree 两个模块组成，**未显式使用 plane 索引 b** 来区分不同 shift 位数。能耗/延时按统一模型估算。

---

## 2. 代码执行路径

PlaneShiftAdd 在 `ProcessingUnitCalculatePerformance` 中有 **4 处** 调用（逻辑相同，参数来源略有不同）：

| 位置 | 分支条件 | 说明 |
|------|----------|------|
| 路径 A | `arrayDupRow*arrayDupCol > 1` 且 `arrayDupRow < numSubArrayRow`，NMpe | 权重矩阵分块、NM 型 PE |
| 路径 B | 同上，CMpe | 权重矩阵分块、CM 型 PE |
| 路径 C | `arrayDupRow*arrayDupCol == 1`，NMpe | 权重在 PE 内分块、NM 型 PE |
| 路径 D | 同上，CMpe | 权重在 PE 内分块、CM 型 PE |

**触发条件**：`param->bitPlaneMappingMode == true` 且 `!CalculateclkFreq`（非时钟计算阶段才计算能耗/延时）。

---

## 3. 模块定义与数量

### 3.1 使用的模块

每次进入 PlaneShiftAdd 分支时，会**临时创建**以下两个局部对象（非全局/成员变量）：

| 模块 | 类型 | 数量 | 作用 |
|------|------|------|------|
| `planeShifter` | `BitShifter` | 1 | 移位寄存器，实现 shift 操作 |
| `planeShiftAdder` | `AdderTree` | 1 | 加法树，实现 shift-add 中的加法 |

### 3.2 与面积模型的关系

面积在 `ProcessingUnitCalculateArea` 中计算（约 258–275 行）：

```cpp
BitShifter shifter(...);
AdderTree shiftAdder(...);
planeShiftArea = (shifter.area + shiftAdder.area) * param->numPlaneShiftUnitsPerPE;
```

- 面积模型中的 `numUnit = peCols = numSubArrayCol * param->numColSubArray`
- 能耗/延时模型中的 `numUnit = weightMatrixCol`（见下节）
- 两者可能不一致，需在审查时确认

---

## 4. 参数计算

### 4.1 中间变量

所有路径共用同一套公式，变量定义如下：

| 变量 | 计算公式 | 含义 |
|------|----------|------|
| `peRows` | `numSubArrayRow * param->numRowSubArray` | PE 内总行数 |
| `planeSumBit` | `param->numBitInput + ceil(log2(peRows + 1))`，最小为 1 | plane partial sum 位宽 |
| `numUnit` | `weightMatrixCol`，若 < 1 则置 1 | 输出通道数 / 并行处理单元数 |
| `numRead` | 见下 | 等效读/操作次数 |

### 4.2 numRead 与 shift 相关计算

```cpp
numRead = (param->numBitInput > 0) 
    ? ceil(numInVector / param->numBitInput) 
    : numInVector;
numRead *= ceil(param->numColMuxed / param->numColPerSynapse);

// shift 位数 b（plane 索引）
int b = param->currentPlaneIndex;
int numReadShift = numRead * (b + 1);

// reuseFactor（仅 time_multiplexed 时）
int reuseFactor = 1;
if (param->planeShiftReuseMode != 0 && param->numPlaneShiftUnitsPerPE > 0) {
    reuseFactor = ceil(synapseBit / numPlaneShiftUnitsPerPE);
}
```

- `numRead`：基础操作次数
- `numReadShift`：按 shift 位数 b 放大，`(b+1)` 表示 plane 0 为 1×，plane 7 为 8×
- `reuseFactor`：time_multiplexed 时，延时乘以该因子

---

## 5. BitShifter 评估

### 5.1 Initialize

```cpp
planeShifter.Initialize(numUnit, planeSumBit, param->clkFreq);
```

| 参数 | 值 | 含义 |
|------|-----|------|
| `_numUnit` | `numUnit` (= weightMatrixCol) | 并行单元数 |
| `_numBit` | `planeSumBit` | 每单元位数 |
| `_clkFreq` | `param->clkFreq` | 时钟频率 |

内部：`numDff = numBit * numUnit`（DFF 数量）

### 5.2 CalculateArea

```cpp
planeShifter.CalculateArea(0, 1e-3, NONE);
```

- `_newHeight = 0`, `_newWidth = 1e-3`
- 用于初始化 DFF 电容等，供 `CalculatePower` 使用
- 面积结果不参与 PE 总面积（面积在 `ProcessingUnitCalculateArea` 中单独算）

### 5.3 CalculateLatency

```cpp
planeShifter.CalculateLatency(numRead);
```

内部逻辑（BitShifter.cpp:100–108）：

1. `dff.CalculateLatency(1e20, 1)` → 单次 DFF 延时
2. `readLatency = dff.readLatency * numRead`

### 5.4 CalculatePower

```cpp
planeShifter.CalculatePower(numRead);
```

内部逻辑（BitShifter.cpp:111–121）：

1. `dff.CalculatePower(numRead, numDff, false)`
2. `readDynamicEnergy = dff.readDynamicEnergy`
3. `leakage = dff.leakage`

DFF 能耗与 `numRead`、`numDff` 相关，并受 `param->gamma` 等影响（在 DFF 内部处理）。

---

## 6. planeShiftAdder (AdderTree) 评估

### 6.1 Initialize

```cpp
planeShiftAdder.Initialize(1, planeSumBit, numUnit, param->clkFreq);
```

| 参数 | 值 | 含义 |
|------|-----|------|
| `_numSubcoreRow` | 1 | 加法树输入数（单路输入） |
| `_numAdderBit` | `planeSumBit` | 加法器位宽 |
| `_numAdderTree` | `numUnit` (= weightMatrixCol) | 并行加法树数量 |
| `_clkFreq` | `param->clkFreq` | 时钟频率 |

### 6.2 CalculateArea

```cpp
planeShiftAdder.CalculateArea(0, 1e-3, NONE);
```

- 与 BitShifter 类似，用于初始化内部 adder 电容
- 面积不参与 PE 总面积

### 6.3 CalculateLatency

```cpp
planeShiftAdder.CalculateLatency(numRead, numUnit, 0);
```

| 参数 | 值 | 含义 |
|------|-----|------|
| `numRead` | 见 4.2 节 | 操作次数 |
| `numUnitAdd` | `numUnit` | 加法树规模（`numSubcoreRow=1` 时影响较小） |
| `_capLoad` | 0 | 负载电容 |

内部：`numUnitAdd != 0` 时，用 `numUnitAdd` 计算 adder tree 级数与每级 adder 数，再乘以 `numRead`。

### 6.4 CalculatePower

```cpp
planeShiftAdder.CalculatePower(numRead, numUnit);
```

| 参数 | 值 | 含义 |
|------|-----|------|
| `numRead` | 见 4.2 节 | 操作次数 |
| `numUnitAdd` | `numUnit` | 加法树规模 |

内部：按 adder tree 结构累加每级 adder 能耗，再乘以 `numAdderTree * numRead`。

---

## 7. 能耗与延时的汇总

### 7.1 延时

```cpp
accumLatency = MAX(planeShifter.readLatency, planeShiftAdder.readLatency);
```

- 取 BitShifter 与 planeShiftAdder 延时的**最大值**
- 假设两者可并行执行

### 7.2 能耗

```cpp
accumEnergy = planeShifter.readDynamicEnergy + planeShiftAdder.readDynamicEnergy;
```

- 两者能耗**相加**

### 7.3 写入 PE 输出

```cpp
*readLatency = MAX(subArrayReadLatency + accumLatency, (*readLatency));   // 路径 A/B
*readLatency += accumLatency;                                             // 路径 C/D

*coreLatencyAccum = MAX(subArrayLatencyAccum + accumLatency, (*coreLatencyAccum));  // 路径 A/B
*coreLatencyAccum += accumLatency;                                         // 路径 C/D

*readDynamicEnergy += accumEnergy;
*coreEnergyAccum += accumEnergy;
debugEnergyAccum_adder += accumEnergy;
```

---

## 8. 面积模型与能耗/延时模型的不一致

| 项目 | 面积（ProcessingUnitCalculateArea） | 能耗/延时（ProcessingUnitCalculatePerformance） |
|------|-------------------------------------|--------------------------------------------------|
| `numUnit` | `peCols = numSubArrayCol * param->numColSubArray` | `weightMatrixCol` |
| `numRead` | 未使用 | `ceil(numInVector/numBitInput) * ceil(numColMuxed/numColPerSynapse)` |
| 复用 | `* param->numPlaneShiftUnitsPerPE` | 未体现 `numPlaneShiftUnitsPerPE` |

建议审查：

1. `numUnit` 在面积与性能中是否应一致（peCols vs weightMatrixCol）。
2. `numPlaneShiftUnitsPerPE` 是否应在能耗/延时中体现（如除以或乘以该因子）。

---

## 9. 已实现的设计要素（2025-03 更新）

1. **plane 索引 b**：Chip 层在 plane 循环中设置 `param->currentPlaneIndex = b`，PE 通过 `param->currentPlaneIndex` 获取当前 plane 索引。
2. **shift 位数**：`numReadShift = numRead * (b + 1)`，shift 位数 b 越大，等效操作次数越多，能耗/延时与 (b+1) 成正比。
3. **reuseFactor**：当 `planeShiftReuseMode != 0` 且 `numPlaneShiftUnitsPerPE > 0` 时，`reuseFactor = ceil(synapseBit / numPlaneShiftUnitsPerPE)`，仅作用于**延时**：`accumLatency *= reuseFactor`。能耗不受 reuseFactor 影响（设计：E_shift = E_shift_base * numOperations）。

---

## 10. 调用位置速查

| 文件 | 行号范围 | 说明 |
|------|----------|------|
| ProcessingUnit.cpp | 428–465 | 路径 A (NM) 与路径 B (CM)，arrayDup 分块 |
| ProcessingUnit.cpp | 641–712 | 路径 C (NM) 与路径 D (CM)，PE 内分块 |

---

## 11. 相关源文件

| 文件 | 内容 |
|------|------|
| `NeuroSIM/ProcessingUnit.cpp` | PlaneShiftAdd 调用与参数计算 |
| `NeuroSIM/BitShifter.cpp` | BitShifter 实现 |
| `NeuroSIM/AdderTree.cpp` | AdderTree 实现 |
| `NeuroSIM/DFF.cpp` | BitShifter 使用的 DFF |
| `NeuroSIM/Param.h` | `bitPlaneMappingMode`, `numPlaneShiftUnitsPerPE` 等 |

---

*文档生成日期：2025-03-14*

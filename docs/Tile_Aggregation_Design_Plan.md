# Tile 级聚合逻辑设计方案

根据 `docs/BitPlane_Mapping_Plan.md` 的设计说明，本文档描述 Tile 层次中 plane-shifted 输出聚合的设计方案。

---

## 1. 设计文档要求

### 1.1 映射流程（第 4 节）

```
4. Tile 级聚合
   - 汇总 Tile 内所有 PE 的 plane-shifted 输出
```

### 1.2 模块级修改清单（第 5.4 节）

- plane-aware floorplan 与 subarray 归并
- PE 级 PlaneShiftAdd 计入面积/能耗/延迟（已在 ProcessingUnit 实现）
- **Tile 内 plane-shifted 输出聚合**

### 1.3 评估公式（第 6.5 节）

```
tileSum = 该 tile 内所有 PE 的 plane-shifted 输出求和
```

---

## 2. 数据流理解

```
                    ┌─────────────────────────────────────────┐
                    │                  Tile                   │
                    │                                         │
  PE₁ ──(planeSum<<b)──┐                                      │
  PE₂ ──(planeSum<<b)──┼──► accumulationCM/NM ──► tileSum    │
  PE₃ ──(planeSum<<b)──┘     (AdderTree)                      │
  ...                                                          │
                    └─────────────────────────────────────────┘
```

- 每个 PE 输出：`(planeSum << b)`，即已完成 PlaneShiftAdd
- Tile 聚合：对同一输出通道上、来自不同 PE 的 plane-shifted 部分和做求和
- 输出：`tileSum`，供 Chip 层进一步聚合

---

## 3. 当前实现分析

### 3.1 现有 accumulationCM / accumulationNM

Tile 已有 `accumulationCM` 和 `accumulationNM`（AdderTree），用于对 PE 输出求和：

| 场景 | 使用条件 | 作用 |
|------|----------|------|
| CM conventional，多行分块 | `ceil(weightMatrixRow/peSize) > 1` | 对同行不同 PE 的部分和求和 |
| CM conventional，无分块 | 始终 | 对 numPE 个 PE 输出求和 |
| NM novel mapping | 始终 | 对 numPE 个 PE 输出求和 |

### 3.2 与设计的一致性

- 设计：`tileSum = 该 tile 内所有 PE 的 plane-shifted 输出求和`
- 当前：accumulationCM/NM 对 PE 输出求和
- 结论：**功能上已满足**，Tile 聚合逻辑与设计一致

### 3.3 bit-plane 模式下的差异

| 项目 | 非 bit-plane | bit-plane |
|------|--------------|-----------|
| PE 输出含义 | 多 bit 权重的 MAC 结果 | `(planeSum << b)` |
| PE 输出位宽 | numBitSubarrayOutput + ceil(log2(numSubArray)) | planeSumBit + b（shift 后变宽） |
| 聚合对象 | PE 部分和 | PE 的 plane-shifted 部分和 |
| 聚合方式 | AdderTree 求和 | 相同（AdderTree 求和） |

---

## 4. 设计方案

### 4.1 总体策略

**沿用现有 accumulationCM/NM 的求和逻辑**，在 bit-plane 模式下仅做参数与条件上的适配，不改变聚合结构。

### 4.2 需要调整的部分

#### 4.2.1 PE 输出位宽（TileInitialize）

当前：

```cpp
numBitPEOutputCM = numBitSubarrayOutput + ceil(sqrt(numSubArrayCM));
accumulationCM->Initialize(numPECM, numBitPEOutputCM, ...);
```

bit-plane 模式下，PE 输出为 `(planeSum << b)`，位宽为：

- `planeSumBit = numBitInput + ceil(log2(peRows+1))`
- 移位后：`planeSumBit + b`（plane b 的输出位宽）

建议：

- 当 `bitPlaneMappingMode` 时：
  - `numBitPEOutput = planeSumBit + b`（b 为当前 plane 索引，即 `param->currentPlaneIndex`）
  - 设计时取最坏：`planeSumBit + (synapseBit - 1)` 以覆盖所有 plane

#### 4.2.2 聚合触发条件

当前条件示例：

- `ceil(weightMatrixRow/peSize) > 1` 时使用 accumulationCM

bit-plane 模式：

- 每个 plane 的 weight 矩阵仍按行分块到多个 PE
- 条件可保持不变，或显式加入 `bitPlaneMappingMode` 分支，逻辑等价即可

#### 4.2.3 能耗与延时归属

- accumulationCM/NM 的能耗、延时计入 `coreEnergyAccum`、`coreLatencyAccum`
- 与当前实现一致，无需改动

### 4.3 不需要改动的部分

- 聚合结构：继续使用 accumulationCM/NM
- 调用顺序：PE 计算 → accumulation 求和 → buffer/IC
- 与 Chip 的接口：Tile 输出 `tileSum`，Chip 按 tile 聚合

---

## 5. 实现清单（建议）

| 序号 | 修改点 | 文件 | 说明 |
|------|--------|------|------|
| 1 | numBitPEOutput 在 bit-plane 下的计算 | Tile.cpp (TileInitialize) | 使用 planeSumBit + b；设计时用 planeSumBit + (synapseBit-1) 覆盖最坏 |
| 2 | accumulation 初始化参数 | Tile.cpp | 确保 numBitAdderBit 覆盖 bit-plane 输出位宽 |
| 3 | （可选）bit-plane 分支 | Tile.cpp | 若逻辑与普通模式相同，可只做参数区分，不强制分支 |

---

## 6. 与 Chip 的衔接

```
Chip 层（按 plane 循环）:
  for b in 0..synapseBit:
    param->currentPlaneIndex = b
    ChipCalculatePerformanceWithMemory(planeMemory_b)
      → TileCalculatePerformance (每个 tile)
        → ProcessingUnitCalculatePerformance (每个 PE)
          → PE 输出 (planeSum << b)
        → accumulationCM/NM 求和 → tileSum_b
      → Chip 汇总各 tile 的 tileSum_b
```

- Tile 聚合的是**同一 plane b** 上各 PE 的 plane-shifted 输出
- Chip 按 plane 循环，每个 plane 的 tileSum 独立
- 跨 plane 的累加（若需要）在 Chip 或更高层完成

---

## 7. 开放点（待确认）

1. **numBitPEOutput 公式**：bit-plane 下为 `planeSumBit + b`；Tile 初始化时用 `planeSumBit + (synapseBit - 1)` 覆盖最大 b。
2. **accumulation 条件**：bit-plane 下是否要单独分支，还是沿用现有条件即可。
3. **面积**：Tile 的 accumulation 面积是否需在 bit-plane 下按新位宽重算（与 Initialize 一致）。

---

*文档生成日期：2025-03-14*

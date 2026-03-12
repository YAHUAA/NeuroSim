# NeuroSim CIM 仿真：GPU 加速与非理想效应建模

本文档说明 DNN+NeuroSim V1.5 框架如何利用 GPU 加速的 PyTorch 张量操作模拟存内计算，以及如何注入噪声并评估非理想效应对 Transformer 等模型准确率的影响。

---

## 一、GPU 加速的 PyTorch 张量模拟

### 1.1 整体流程

框架通过 PyTorch 张量在 GPU 上完成 CIM（Compute-In-Memory）仿真：

- `inference.py` 中将模型和数据放在 GPU：`model.to(device)`，`device = torch.device(f"cuda:{args.gpu}")`
- `quantize.py` 推理时：`model(images.cuda())`
- 所有张量运算（矩阵乘、量化、噪声注入等）均在 GPU 上执行，利用 PyTorch 的 CUDA 后端

### 1.2 核心计算路径

CIM 线性层和卷积层使用 `CIM.simulate_array()` 模拟存内矩阵运算。当 `args.hardware=True` 时，调用 `ADC_output()` 模拟非理想硬件；否则使用理想 `torch.matmul`。

**simulate_array 核心逻辑**（`pytorch_quantization/cim/modules/macro.py`）：

```python
for i in range(self._cim_args.cycles_per_input):
    for j in range(self._cim_args.cells_per_weight):
        if self._cim_args.hardware:
            out = self.ADC_output(input, weight, weight_min, j)
        else:
            out = torch.matmul(input.to(torch.float32), weight.to(torch.float32))
        # 后续 ADC 量化、partial sum 累加等
```

**ADC_output 模拟线性 I-V/Q-V 关系**：

```python
V_in = self._cim_args.vdd * inputs.to(torch.float32)
analog_out = V_in @ memory_states
V_out = analog_out * self._cim_args.amp_feedback
ADC_out = torch.round(scale * V_out)
```

所有矩阵乘、量化、噪声采样均使用 `torch.*` 操作，自动利用 GPU 加速。

### 1.3 量化加速

量化模块使用 CUDA 扩展（`tensor_quant_gpu.cu`）中的 `cuda_ext.fake_tensor_quant`，当输入在 CUDA 上时优先调用 GPU 实现，进一步提高仿真速度。

---

## 二、噪声注入与非理想效应

非理想效应在 `ADC_output()` 和 `simulate_array()` 中注入，均通过 PyTorch 张量操作在 GPU 上执行。

### 2.1 读出噪声（Read Noise）

- **参数**：`--read_noise`（电导相对标准差）
- **实现**：对权重单元和参考单元电导加高斯噪声

```python
if self._cim_args.read_noise > 0:
    memory_states = torch.normal(mean=memory_states, std=memory_states*self._cim_args.read_noise)
    memory_states_ref = torch.normal(mean=memory_states_ref, std=memory_states_ref*self._cim_args.read_noise)
```

### 2.2 输出电压 / ADC 噪声（Output Noise）

- **参数**：`--output_noise`
  - `> 0`：对 ADC 输出加高斯噪声
  - `= -1`：从 `--output_noise_file` 的 CSV 中加载 mean/std（用于 SPICE 或实测）

```python
if self._cim_args.output_noise > 0.0:
    ADC_out = torch.normal(mean=ADC_out_ref.to(torch.float32), std=self._cim_args.output_noise)
elif self._cim_args.output_noise == -1.0:
    ADC_out = torch.normal(mean=self.output_noise_means[ADC_out_ref], std=self.output_noise_stds[ADC_out_ref])
```

### 2.3 器件漂移（Drift / Retention）

- **参数**：`--t`（保持时间）、`--v`（漂移系数）、`--detect`（0：随机，1：固定）、`--target`
- **实现**：电导按 `t^(v*sign)` 缩放，模拟 RRAM 等器件的漂移

```python
ratio = self._cim_args.t ** (self._cim_args.v * sign)
memory_states = torch.clamp((memory_states * ratio), lower, upper)
```

### 2.4 器件变异（Device Variation）

- **参数**：`--mem_states_file` 中定义各存储态的 mean 和 std
- **实现**：从 Gaussian 分布采样电导，模拟工艺/器件变异

```python
sampled_memory_states = torch.normal(
    mean=self.mem_mean_gaussian[weights],
    std=self.mem_std_gaussian[weights],
    generator=gen
)
```

### 2.5 Stuck-at 故障（Stuck-at Faults）

- **参数**：`--rate_stuck_0`、`--rate_stuck_1`
- **实现**：随机将部分存储单元固定在 0 或 1

---

## 三、对 Transformer 准确率的评估

### 3.1 评估流程

`quantize.py` 中的 `evaluate()` 在 GPU 上运行完整前向传播，统计 Top-1 准确率：

```python
def evaluate(model, args, criterion, data_loader, num_batches, ...):
    model.eval()
    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            correct += (predicted == labels).sum().item()
    return 100 * correct / total
```

### 3.2 模型替换

框架通过 `quant_modules.initialize()` 将 `nn.Linear` 和 `nn.Conv2d` 替换为 CIM 版本：

- `nn.Linear` → `CIMLinear`
- `nn.Conv2d` → `CIMConv2d`

Swin-T 等 Transformer 中的 Linear 和 Conv 层同样会被替换，推理时自动经过 CIM 仿真路径（含噪声与非理想效应）。

### 3.3 使用方式

1. 启用硬件仿真：`--hardware 1`
2. 配置噪声与可靠性参数，例如：

```bash
python inference.py --model swin_t --dataset imagenet \
    --hardware 1 \
    --read_noise 0.1 \
    --output_noise 0.05 \
    --rate_stuck_0 0.01 \
    --rate_stuck_1 0.01 \
    --v 0.01 \
    --t 1000
```

3. 运行完成后得到考虑非理想效应的 Top-1 准确率。

---

## 四、参数速查表

| 参数 | 说明 | 典型取值 |
|------|------|----------|
| `--read_noise` | 电导读出噪声标准差（相对值） | 0.0, 0.1 |
| `--output_noise` | ADC 输出电压噪声标准差；-1 表示从文件加载 | 0.0, 0.1, -1 |
| `--output_noise_file` | 输出噪声统计 CSV 路径 | "output_noise.csv" |
| `--t` | 保持时间 | 1, 1000, 1e6 |
| `--v` | 漂移系数 | 0.00, 0.01 |
| `--detect` | 漂移方向（0：随机，1：固定） | 0, 1 |
| `--target` | 固定方向漂移的目标（0–1） | 0.0, 0.5, 1.0 |
| `--rate_stuck_0` | 卡在 0 的单元比例 | 0.00, 0.01 |
| `--rate_stuck_1` | 卡在 1 的单元比例 | 0.00, 0.01 |
| `--mem_states_file` | 存储态 mean/std 的 CSV | "mem_states.csv" |
| `--hardware` | 是否启用硬件仿真 | 0, 1 |

---

## 五、相关文件

| 文件 | 作用 |
|------|------|
| `inference.py` | 主入口，解析参数、加载数据、调用 `quantize_model` 和 `evaluate` |
| `quantize.py` | 模型量化、CIM 替换、`evaluate` 实现 |
| `pytorch_quantization/cim/modules/macro.py` | CIM 核心：`simulate_array`、`ADC_output`、噪声与可靠性建模 |
| `pytorch_quantization/cim/modules/cim_linear.py` | CIMLinear 前向与 `simulate_array` 调用 |
| `pytorch_quantization/cim/modules/cim_conv.py` | CIMConv2d 前向与 CIM 仿真 |
| `pytorch_quantization/tensor_quant.py` | 量化函数（含 CUDA 加速） |

---

*文档基于 NeuroSim 2DInferenceV1.5 代码整理。*

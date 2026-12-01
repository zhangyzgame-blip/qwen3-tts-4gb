# qwen3-tts-4gb

在 RTX 3050 Laptop **4 GB** 显卡上，Qwen3-TTS 1.7B Base BF16 生成 **29.60 秒**中文音频的合成耗时中位数为 **22.86 秒**，相当于 **1.29× 实时**。

| 档位 | 4 GB BF16 音频 | 4 GB 合成中位数（最快～最慢） | 峰值分配显存 | 4 GB RTF | CPU FP32 音频 | CPU 合成 | CPU RTF |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 10 秒 | 10.00 s | 7.83 s（7.25～8.37 s） | 3264 MiB | 0.783 | 10.48 s | 113.01 s | 10.78 |
| 30 秒 | 29.60 s | 22.86 s（22.22～24.60 s） | 3313 MiB | 0.772 | 27.76 s | 272.62 s | 9.82 |
| 60 秒 | 59.36 s | 47.10 s（45.64～48.99 s） | 3361 MiB | 0.794 | 60.08 s | 708.43 s | 11.79 |

## 为什么需要它

模型权重、注意力缓存和波形解码的临时缓冲区会争用显存。语音变长时，静态缓存可能在生成开始前就触发显存不足。这里让 CPU 内存和显存分时存放模块，语音生成使用 BF16 权重。

bon5co 记录了实验性 INT4 在部分输入上可能出现的音质下降。另一个同文本、同种子的对照中，BF16、旧 INT4、改进 INT4 分别产出 12.2、20.9、14.9 秒。量化后的音质和结束位置都需要验证。上表的官方 PyTorch CPU FP32 路径耗时约为音频时长的 10～12 倍。[bon5co 的量化记录](https://github.com/bon5co/qwen3-tts/blob/main/docs/quantization.md#int4-experimental) · [同种子量化对照](https://github.com/gabriele-mastrapasqua/qwen3-tts/blob/main/docs/quant-sub4.md)

## 怎么做到的

1. 语音码生成时，Talker 的 28 层都在 GPU。短音频做波形解码时保留 22 层。超过 160 个语音码帧（约 12.8 秒）时保留 18 层，为波形解码腾显存。
2. 码本预测器在启动时捕获 CUDA Graph，完整覆盖每帧剩余 15 个码本的生成。Talker 在每次请求的预填充之后捕获另一张图。模型层在**生成语音码与解码波形之间**搬运，逐帧生成期间复用设备上的权重。
3. 文本嵌入表放在 CPU，GPU 只接收当前文本查出的向量。模型常驻，参考音色在预热时计算并复用。
4. 短音频解码若遇到显存不足，释放额外的 4 层后用已有语音码重试波形解码。
5. 逐帧路径用输入形状判断预填充，在 GPU 上校验主采样概率，并缓存一份禁用码掩码。额外提供 `hybrid` 模式，保留码本预测器的 Graph。Talker 改用动态缓存，22 层 KV 在内存，6 层 KV 在 GPU。

## 实测

10、30、60 秒是样例档位。三档对应三篇不同的原创中文文本，WAV 保留模型自然结束时的长度。30 和 60 秒两档在一次生成中逐步送入文本，短档采用一次预填充。本机语音识别未发现整句漏读。GPU 每档取 5 次成功结果，CPU 每档测 1 次。[GPU 逐次计时](benchmark/gpu-runs)

| 档位 | 输入文本 | 4 GB 混合推理 | 纯 CPU |
| --- | --- | --- | --- |
| 10 秒 | [雨后窗台](examples/10s.txt) | [WAV](benchmark/mixed/10s.wav) · [计时](benchmark/mixed/10s.json) | [WAV](benchmark/cpu/10s.wav) · [计时](benchmark/cpu/10s.json) |
| 30 秒 | [车站书店](examples/30s.txt) | [WAV](benchmark/mixed/30s.wav) · [计时](benchmark/mixed/30s.json) | [WAV](benchmark/cpu/30s.wav) · [计时](benchmark/cpu/30s.json) |
| 60 秒 | [社区修理摊](examples/60s.txt) | [WAV](benchmark/mixed/60s.wav) · [计时](benchmark/mixed/60s.json) | [WAV](benchmark/cpu/60s.wav) · [计时](benchmark/cpu/60s.json) |

本机是 Windows 11、i5-11400H、RTX 3050 Laptop 4 GB 和约 40 GiB 内存。两种模式使用同一份官方 Base 权重、同一份合成参考 WAV、同样的文本和种子 42。CPU 路径用 6 个 PyTorch 线程，全程在 CPU 运行。两种模式均使用 PyTorch 2.4.1+cu118。计时从热机后发起合成到拿到波形，覆盖语音码生成、模块搬运和波形解码。WAV 写盘单独计时。显存为各档成功测量中的最大 PyTorch 分配峰值，JSON 同时记录峰值预留量。

GPU 前四轮在同一进程完成。第五轮 60 秒档在分配 Talker 静态缓存时显存不足，重启推理进程后同配置用时 47.10 秒，计入该档中位数。两条 60 秒样音的 WAV 哈希有差异，时长和转写相同。各档主样音对应中位数组，其他组保留计时和 WAV 哈希。

`RTF = 合成耗时 ÷ 音频时长`，越小越快。实时倍速是 RTF 的倒数。

回报自己的结果时可复制这行，并附上 JSON。

| 硬件与模式 | 显存容量 / PyTorch 分配峰值 | 样例 | 音频时长 | 合成耗时 | RTF |
| --- | --- | --- | --- | --- | --- |
| GPU、CPU、系统、模型精度 | GB / MiB | 10 / 30 / 60 秒 | s | s | 耗时 ÷ 音频时长 |

## 对比公开数据

| 全 GPU 方案 | 公开速率 | 10 秒估算 | 30 秒估算 | 60 秒估算 |
| --- | --- | ---: | ---: | ---: |
| Vox Vulkan BF16 · RTX 3050 6 GB | RTF 0.62 | 6.20 s | 18.60 s | 37.20 s |
| Faster Qwen3-TTS BF16 · Windows RTX 4060 | 1.83× 实时 | 5.46 s | 16.39 s | 32.79 s |

Vox 的 BF16 数据来自约 13 秒的热机音频，采用全 Vulkan 列。Faster Qwen3-TTS 使用热机后的英文样本。表里的三档按公开速率线性换算。各方案的显卡、文本和解码方式不同。我们的 30 秒档为 1.29× 实时，约是公开 4060 速率的 71%。[Vox 原始数据](https://github.com/dariumi/Vox#performance) · [Faster Qwen3-TTS 原始数据](https://github.com/andimarafioti/faster-qwen3-tts#17b-model) · [计时代码](https://github.com/andimarafioti/faster-qwen3-tts/blob/main/benchmarks/throughput.py)

## 安装与复现

使用 Windows x64 和 Python 3.12。在仓库目录打开 PowerShell。如果 Python 已加入 PATH，也可用 `python -m venv .venv`。

```powershell
py -3.12 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install -r requirements-cu118.txt
& $python -m pip install -r requirements.txt
& $python benchmark.py --mode mixed --output outputs/mixed
& $python benchmark.py --mode cpu --output outputs/cpu
```

首次运行会下载官方模型。已有权重时，用 `--model "C:\path\to\Qwen3-TTS-12Hz-1.7B-Base"` 指向包含 safetensors 的完整模型目录。仅用 CPU 时，可用 `requirements-cpu.txt` 安装 CPU 版 PyTorch。用 `--seconds 30` 单独测一个档位，用 `--repeat 5` 循环测量。若静态缓存放不下，可用 `--mode hybrid --seconds 60` 测动态缓存。

自定义文本和参考音频可直接调用运行时。

```python
import soundfile

from runtime import BASE_MODEL, VoiceRuntime

voice = VoiceRuntime(BASE_MODEL, "examples/reference.wav", mode="cuda-graph")
result = voice.synthesize("雨刚停，窗台上的水珠还没干。", seed=42)
soundfile.write("reply.wav", result.samples, result.sample_rate, subtype="PCM_16")
```

## 限制

- 运行时只接受 Qwen3-TTS-12Hz-1.7B-Base。0.6B Base 的 Talker 同样有 28 层，隐藏维度更小，需要单独适配和验证。[0.6B 官方模型配置](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-Base/blob/main/config.json)
- 18 层、22 层和 160 帧按 4 GB 调整。显存更大的显卡仍会按这些常数分配，当前数据只覆盖实测设备。
- 本次运行仅验证 Windows 11、Python 3.12.14、PyTorch 2.4.1+cu118、Transformers 4.57.3 和 qwen-tts 0.1.1。
- 重复录制 Talker Graph 时，进程占用的显存会增长。较长的连续请求可能需要重启进程或改用动态缓存。详见第五轮记录。
- 内存建议至少为 16 GB，因为采用的是混合推理，所以会存在部分内存占用

## 不包含

模型权重、训练数据、角色适配器和角色声音。本仓库的参考 WAV 是用 eSpeak NG 的普通话合成声线生成的。示例均为这份参考音色经过 Qwen3-TTS 生成的原创文本朗读。[eSpeak NG](https://github.com/espeak-ng/espeak-ng) · [参考文本](examples/reference.txt)

## 许可

代码使用 [Apache-2.0](LICENSE)。运行时依赖的 Qwen3-TTS 代码和 1.7B Base 权重由 Qwen 团队发布。[Qwen3-TTS](https://github.com/QwenLM/Qwen3-TTS) · [1.7B Base 权重](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base)

## English summary

Qwen3-TTS 1.7B Base runs in BF16 on a Windows RTX 3050 Laptop with 4 GB of VRAM. Five warm runs produced a 29.60-second Mandarin sample in a median of 22.86 seconds. The repository includes three Mandarin prompts, generated WAVs, per-stage timings and a CPU FP32 comparison.

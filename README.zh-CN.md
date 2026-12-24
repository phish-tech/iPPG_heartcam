# iPPG-HeartCam

**摄像头测心率 — 无需可穿戴设备，无需额外硬件。**

[![CI](https://github.com/phish-tech/iPPG_heartcam/actions/workflows/ci.yml/badge.svg)](https://github.com/phish-tech/iPPG_heartcam/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-green)](LICENSE)

[English](README.md) | **简体中文**

iPPG-HeartCam 通过普通网络摄像头测量心率（HR）、心率变异性（HRV）与压力指数，
核心技术是远程光电容积脉搏波（rPPG/iPPG）：利用面部皮肤血流引起的
细微、周期性的颜色变化。

```
摄像头 ──▶ 人脸跟踪 ──▶ 前额 ROI RGB ──▶ POS rPPG ──▶ FFT 心率
                                          │
                                          ├──▶ LF/HF（HRV）
                                          └──▶ RMSSD ──▶ 压力等级
```

> [!IMPORTANT]
> iPPG-HeartCam 是科研与教育工具，**不是医疗器械**，
> 不得用于诊断或任何临床决策。

## 特性

- **实时测量**：实时 HUD 界面，同步显示心率、信噪比、rPPG 波形与压力仪表。
- **经过验证的管线**：POS 投影（Wang 等，2017）、带谐波剔除的 FFT 心率
  估计、包络谱 LF/HF、伪迹剔除的 RMSSD。
- **没有摄像头也能用**：离线分析视频文件，或运行合成信号演示
  （`heartcam demo`）直接查看估计器效果。
- **无头友好**：所有组件均可作为库导入，不依赖任何显示界面。
- **质量感知**：内置预检（帧率、人脸检出率、ROI 亮度）与 SNR 门控，
  从源头挡住坏数据。

## 安装

要求 Python 3.10+。

```bash
pip install iPPG_heartcam       # 从 PyPI 安装（发布后）
# 或从源码安装：
git clone https://github.com/phish-tech/iPPG_heartcam
pip install ./iPPG_heartcam
```

## 快速上手

```bash
heartcam demo                    # 合成信号演示，无需摄像头
heartcam check                   # 摄像头与信号质量诊断
heartcam run                     # 实时测量（按 q 退出）
heartcam run --video face.mp4    # 离线：分析视频文件
heartcam run --duration 60 --no-display   # 无头模式录制 60 秒
```

每次测量会话保存在 `heartcam_sessions/` 目录下：

```
rgb_signal.npy   逐帧前额 ROI 平均 RGB
timestamps.npy   采集时间戳（墙钟时间）
luminance.npy    ROI 亮度（质量代理指标）
rppg.npy         整段记录的 POS 波形
session.json     指标历史、质量摘要、配置快照
```

## 库用法

```python
import numpy as np
from ippg_heartcam import pos, estimate_hr

fs = 30.0
# rgb: (N, 3) 数组，逐帧前额 ROI 平均 RGB
rppg = pos(rgb)
result = estimate_hr(rppg, fs=fs)
print(f"{result.hr_bpm:.1f} BPM (SNR {result.snr_db:.1f} dB)")
```

也可以直接使用完整的实时管线：

```python
from ippg_heartcam.config import HeartCamConfig
from ippg_heartcam.session.monitor import LiveMonitor

monitor = LiveMonitor(HeartCamConfig())
monitor.start()
for frame in frames:                  # 你的摄像头循环
    monitor.process_frame(frame)      # BGR np.ndarray
metrics = monitor.snapshot()          # hr_bpm, snr_db, lf_hf, rmssd_ms, ...
monitor.stop()
```

## 工作原理

1. **人脸与 ROI** — Haar 级联跟踪器锁定最大人脸，采样前额区域
   （人脸框上部 35%）；过暗或颜色平坦的帧直接拒绝。
2. **rPPG 提取** — 逐帧 RGB 均值做通道归一化后，投影到与肤色方向
   正交的平面上（POS），分离出脉搏分量。
3. **心率** — 0.7–4 Hz 带通 + 补零 FFT + 峰值检测（含半频谐波剔除）；
   估计值经 SNR 门控与中值平滑。
4. **HRV** — 包络谱法计算 LF/HF（rPPG 包络的逐搏调制），亚采样峰值
   插值 + 生理门控计算 RMSSD。
5. **压力指数** — HR / LF-HF / RMSSD 相对基线的偏离组合为 4 级指数，
   带滞回机制。

## 测量建议

- 保持静止、正对摄像头，光照充足均匀（正面自然光最佳，避免强逆光）。
- 首个可靠心率估计约需 10 秒；HRV 约需 60 秒。
- SNR 越高越可信：高于 ~6 dB 为可靠；低于 3 dB 时估计值会被抑制。

## 局限性

- 运动伪迹（说话、头部移动）会降低精度。
- 弱光、浓妆或遮挡（刘海、镜框）会削弱信号质量。
- 精度为消费级摄像头水平（良好条件下典型误差数 BPM），
  不属于临床级精度。

## 开发

```bash
pip install -e ".[dev]"
pytest                 # 34 个测试，无需摄像头
ruff check src tests
```

开发流程见 [CONTRIBUTING.md](CONTRIBUTING.md)。单元测试全部使用合成生理
信号，整个测试套件可在无摄像头、无显示器的 CI 环境运行。

## 路线图

- [ ] Web 仪表盘（FastAPI + WebSocket），作为 OpenCV HUD 的替代
- [ ] 可选 LLM 对话插件（生理感知智能体）
- [ ] 人脸检测从 Haar 级联迁移到 FaceDetectorYN（YuNet），
      支持 OpenCV >= 5.1
- [ ] 更多 rPPG 算法（CHROM、Green/ICA），统一接口
- [ ] 公开数据集基准测试（UBFC-rPPG、PURE）

## 引用

如果你在研究中使用 iPPG-HeartCam，请引用本软件及相关的 iPPG 研究：

**软件** — 通过 [CITATION.cff](CITATION.cff) 引用：

```bibtex
@software{ippg_heartcam,
  author = {phish-tech},
  title  = {iPPG-HeartCam: Camera-based heart rate (rPPG/iPPG) measurement
            and stress monitoring toolkit},
  year   = {2026},
  url    = {https://github.com/phish-tech/iPPG_heartcam},
  license = {Apache-2.0}
}
```

**相关论文**（作者的接触式/非接触 iPPG 研究）：

![Gu et al. 2026 的实验室信号采集系统](docs/assets/paper_fig1.png)

*实验室信号采集系统：(a) 高精度 iPPG 摄像头，(b) mmWave 毫米波雷达，
(c) CNAP 参考血压。图片引自 Gu et al. 2026, IEEE Sensors Journal,
© 2026 IEEE。*

```bibtex
@article{gu2026synergistic,
  author  = {Gu, Boyuan and Sun, Haiyang and Liu, Yongjie and Ma, Guangji
             and Sun, Guanghao and Ding, Xiaorong},
  title   = {Synergistic Blood Pressure Estimation via Contactless mmWave
             Radar and Imaging Photoplethysmography: A Feasibility Study},
  journal = {IEEE Sensors Journal},
  volume  = {26},
  number  = {17},
  pages   = {26607--26617},
  year    = {2026},
  doi     = {10.1109/JSEN.2026.3706110}
}
```

## 许可证

Apache-2.0 — 详见 [LICENSE](LICENSE)。

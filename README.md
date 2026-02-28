# Aimira AI 智能镜 MVP

面向女生化妆场景的实时智能镜：摄像头分析妆面状态，输出步骤建议与纠偏建议，并支持按键语音问答。  
默认不落盘人像和音频，断网时自动降级为本地视觉建议模式。

## 已实现能力

- `GET /health`：设备、网络、云服务与指标状态。
- `POST /session/start`、`POST /session/end`：会话生命周期管理。
- `POST /voice/query`：按键语音/文本输入 -> 对话回复 + TTS任务。
- `WS /ws/mirror`：
  - `vision_update`（300ms）
  - `advice_update`（1000ms）
  - `system_state`（状态变化或云状态变化）
- `GET /video/stream`：镜面实时视频流（MJPEG）。
- 视觉指标：`lighting/pose/base_evenness/brow_symmetry/lip_overflow/confidence`。
- 建议引擎：底妆均匀度、眉形对称、口红越界三类纠偏。
- 运行状态机：`idle/analyzing/listening/responding/offline_fallback`。

## 快速启动

1. 安装依赖（建议 Python 3.11）：

```bash
python -m venv .venv
. .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

2. 配置环境变量：

```bash
cp .env.example .env  # Windows: copy .env.example .env
```

默认 `USE_MOCK_AI=true`，可在无云Key时先跑完整链路。  
若接入通义千问，设置 `QWEN_API_KEY` 并将 `USE_MOCK_AI=false`。

3. 启动：

```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000
```

4. 访问：

- 镜面UI：`http://localhost:8000/`
- 接口文档：`http://localhost:8000/docs`

## 接口契约（核心字段）

### VisionSignals

`face_detected, lighting_score, pose_score, base_evenness_score, brow_symmetry_score, lip_overflow_score, confidence`

### AdviceCard

`id, category(base|brow|lip), level(info|warn), message, action_step, ttl_ms`

### ChatTurn

`session_id, transcript, latest_vision_signals, reply_text, tts_text, latency_ms`

### SystemState

`idle | analyzing | listening | responding | offline_fallback`

## 前端交互

- `按住说话`：按住录音，松开发送到 `/voice/query`。
- 调试输入：直接文本提问（便于无麦环境验证）。
- WebSocket 实时更新评分、建议和系统状态。

## 测试

```bash
pytest -q
```

## 树莓派部署（systemd）

项目包含示例文件：`deploy/aimira.service`。

```bash
sudo cp deploy/aimira.service /etc/systemd/system/aimira.service
sudo systemctl daemon-reload
sudo systemctl enable --now aimira.service
```

## 说明

- 默认不保存原始视频帧和音频。
- 本项目仅用于化妆辅助，不提供医疗结论或诊断。


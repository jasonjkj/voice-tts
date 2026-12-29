---
name: voice
description: >-
  语音子技能。需要把话合成语音 mp3（八声线 tender/teasing/sharp/cold/fierce/playful/deep/lazy），
  或做语音听识（VAD / ASR / 回声 / 打断）与通用流式说（speak_stream）时使用。
---

# Voice · 语音子技能

把「要说什么」→「用什么声线」→「生成 mp3」。发声走 **`voice-bff`**（或本仓 `scripts/enter.py`）。
**0.5.0 起**本包三模块三配置：听（`listen`）/ 通用流式说（`tts`）/ 音色（`voice`），纯 Python，按 extras 选装。

```bash
git clone git@github.com:jasonjkj/voice-tts.git skills/voice
pip install -e "skills/voice[all]"       # base 仅 PyYAML；speak/tts/listen/listen-local 可选
python3 skills/voice/scripts/enter.py --text "睡吧，我在" --voice-mode tender --out /tmp/out.mp3
```

配置：包内默认 `voice_skill/config/{listen,tts,voice}.default.yaml` 为真源；用户覆盖放
`$VOICE_HOME/<kind>.yaml` 或 `./<kind>.yaml` / `./<kind>.local.yaml`（voice 另支持
`$VOICE_HOME/voice-config.json` JSON 覆盖层，须 0.5.0 英文 schema；包内不再携带旧 JSON）。
`enter.py` 默认 `ZHIQIU_VOICE_ROOT`/`VOICE_HOME`=本仓。**schema key 全英文 id，旧中文 key 直接报错并提示新名。**

生成后输出 mp3 路径；宿主发附件时用 `MEDIA:<path>`。

## 八声线（voice-mode，英文 id）

同一角色的语气变化，不是换人设。**不指定声线时默认跟随当日情绪状态**（`VOICE_MOOD_JSON` → `mood_id`）。克隆主线把 `clone_styles` 文案注入 voiceclone；`mimo` / `edge` 仍吃 rate/pitch。

| id | 声线 | rate | pitch | 效果 |
|----|------|------|-------|------|
| `tender` | 🌙 温柔 | +0% | +5Hz | 软、护、轻声细语 |
| `teasing` | 🔥 魅惑 | +15% | +8Hz | 克制撩，七分留三分 |
| `sharp` | 🧠 清醒 | +0% | -15Hz | 一针见血，直接点破 |
| `cold` | ❄️ 冷面 | +20% | -20Hz | 果断、命令式、我担着（手动专用） |
| `fierce` | ⚡ 热烈 | +20% | +5Hz | 热烈直白，不拐弯 |
| `playful` | 😋 俏皮 | +15% | +10Hz | 活泼爱闹，损你是闹你 |
| `deep` | 🌘 深沉 | -10% | -10Hz | 话少但每句有分量 |
| `lazy` | 😴 慵懒 | -20% | +0Hz | 拖尾带倦，你有事我第一个到 |

旧中文值（`--voice-mode 温柔`、`mood="温柔"`、`role="示例"`）已移除，统一报错提示英文 id（如 `tender` / `default`）。

## 发声（出向）

```bash
voice-bff --text "睡吧，我在" --voice-mode tender --out /tmp/out.mp3
voice-bff --text "去做。我担着。" --voice-mode cold --out /tmp/out.mp3
voice-bff --list-voice-modes
```

主人说「读/朗诵/背诵/念 + 诗/文」→ **出音频**（`MEDIA:<path>`），不要只回文字。

### Python API（音色）

```python
from voice_skill import speak

path = speak("亲亲，我在呢", mood="tender")
path = speak("通知你一声", provider="edge")
```

- 不传 `mood`/`auto_mood` → 读 `VOICE_MOOD_JSON` 定声线
- `out` 缺省 → `VOICE_HOME/out/tts_<时间戳>.mp3`
- 全失败抛 `RuntimeError`；空文本抛 `ValueError`；旧中文 mood/role 抛 `ConfigError`

### 通用流式说（tts）

```python
import asyncio
from voice_skill.tts import speak_stream

async def main():
    async for chunk, mime in speak_stream("睡吧，我在。晚安。"):
        ...  # bytes + mime（audio/mpeg 等）

asyncio.run(main())
```

- 参数：`config=`（dict / 配置文件）、`mood=`（英文 id）、`role=`（仅影响 voice-skill）、`voice=`
- 默认链 `edge-direct` → `volc-plan-tts` → `mimo_tts`；备用环缺 key 跳过告警，现役 fail-closed
- 自定义 provider：`providers_extra`（mapping 或带 `name` 的 list 追加）或 `type: pkg.mod:Class`；
  自定义类 `__init__(self, cfg)` 接收 provider 条目 dict，实现 `synthesize` / `synthesize_sync` / `stream_sentence` 之一
- hooks：`on_sentence` / `on_chunk` / `on_provider_fallback` / `on_error`（可 `async def`）

## provider 主备（示例 voice）

`active` 段人手动改（AI 不要改配置）：

```json
"active": {
  "mode": "auto",
  "primary": "mimo-clone",
  "secondary": "edge"
}
```

不指定 `--provider` 时按此回退。也可用 `providers_extra` 追加自定义引擎（见 `config.example.yaml`）。

## 声线约定

- `--voice-mode` 优先于 `--mood`；与 `--auto-mood` 同用时关掉随机
- 未指定声线 → 情绪直连；读不到 → default，不烧流程
- 声线是语气不是人设
- `voices` 预置 key 全英文非真人名（`female_scholar` / `male_deep` / `default` 等）

## 听（入向）

```bash
pip install -e ".[listen]"          # VAD / 音频 + 火山云 ASR（numpy + aiohttp）
pip install -e ".[listen-local]"    # 本地 SenseVoice / X-ASR（numpy + sherpa-onnx）
```

```python
from voice_skill import Listener, create_vad, create_asr

lst = Listener()                      # 默认 listen 配置；可传 dict / LoadedConfig
events = lst.push(frame, barge_guard=False)   # frame: int16 ndarray 20ms@16k
lst.set_playback(True, reference=b"")  # 播放态 + 可选参考音（音频回声槽）
lst.note_ai_sentence("我在呢")         # 文本回声过滤
# 低层：
vad = create_vad({"provider": "energy", "providers": {"energy": {}}})
asr = create_asr({"provider": "fake", "providers": {"fake": {"text": "你好"}}})
```

- 设备侧播放/AEC 通过 `PlaybackGate` 协议（只约定 `set_playback(playing)`）接入；
  `reference` 经 `Listener.set_playback(playing, reference=None)` 传给音频回声槽；Android Kotlin AEC 不随包分发。
- 缺可选依赖抛 `MissingDependencyError`（文案含 extras 安装命令），不静默降级。
- 听侧配置独立（`listen.default.yaml` + `$VOICE_HOME/listen.yaml` 等），env 前缀 `ZHIQIU_VOICE_LISTEN_*`。
- 自定义槽位填 `pkg.mod:Class`（VAD / ASR / echo.audio / echo.text / barge.provider）；类须无参实例化
  （可带默认参数，不注入配置 dict），样例见 `examples/echo_provider_example.py`。

## 文件

| 文件 | 说明 |
|------|------|
| `voice_skill/speak.py` | `voice-bff` 入口 |
| `voice_skill/voice.py` | 音色引擎（八声线） |
| `voice_skill/config/*.default.yaml` | 三模块默认配置（listen / tts / voice） |
| `voice_skill/tts/` | 通用流式说：`speak_stream` / `TtsEngine` / providers（0.5.0） |
| `voice_skill/listen/` | 听侧：Listener / VAD / ASR / echo / barge |
| `voice_skill/audio/` | 听说共用音频帧切片 / 封包 / mp3→pcm |
| `voice_skill/policy/` | 流式策略 / 情绪策略 / 运行日志（纯 stdlib） |
| `voice_skill/slots.py`、`hooks.py`、`facade.py` | 槽位 / hooks / Voice 门面（0.5.0） |
| `examples/echo_provider_example.py` | 自定义回声音频/文本槽样例 |

## 依赖 / 环境

- 包：`voice-skill`（仓 `jasonjkj/voice-tts`）；base 仅 `PyYAML>=6`；extras
  `[speak]`（openai、edge-tts）/ `[tts]`（aiohttp、edge-tts）/ `[listen]`（numpy、aiohttp）/
  `[listen-local]`（numpy、sherpa-onnx）/ `[all]`
- `MIMO_API_KEY`、`ARK_AGENTPLAN_API_KEY`（火山）、`ffmpeg`（克隆提速）

| 变量 | 作用 |
|------|------|
| `VOICE_HOME` | 配置/数据根 |
| `VOICE_MOOD_JSON` | 当日情绪 JSON |
| `VOICE_CONFIG_PATH` | 显式 voice 配置路径 |
| `ZHIQIU_VOICE_LISTEN_CONFIG` / `ZHIQIU_VOICE_TTS_CONFIG` | 显式 listen / tts 配置文件 |
| `VOICE_DOTENV` | 显式 `.env`（含 `MIMO_API_KEY`） |
| `MIMO_API_KEY` | MiMo 主线 key |
| `ZHIQIU_VOICE_LOG_FILE` | 运行日志落盘（可选，缺省只控制台） |
| `ZHIQIU_VOICE_LISTEN_MODEL_ROOT` | 本地 ASR 模型相对路径基准（可选） |

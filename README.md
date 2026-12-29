# voice-skill（语音：听 + 说）

> 公开 pip 包 **`voice-skill`**（真源仓库 `jasonjkj/voice-tts`）。
> **0.5.0 起三模块 × 三配置**（纯 Python）：**听**（VAD / ASR / 回声 / 打断 / `Listener`）、
> **说·通用流式**（`speak_stream` / `TtsEngine` 编排 + 多 provider）、**说·音色**（八声线 + MiMo 克隆 + edge 兜底）。
> 调用方经 `requirements.txt` 以 **git tag 锁版本**消费本包（按需选 extras）。
> 本文件是自包含参考——一个没读过源码的模型照此即可完成 **用法 / 配置 / 宿主接线 / 同步**。

---

## 1. 定位

- **听（listen）**：把「收到声音」→「VAD 判句」→「回声过滤」→「ASR 转写」→「打断判定」接起来；
  含 `Listener` 门面、音频帧切片/编码、热词、运行日志；设备层以 `PlaybackGate` 协议接入。
- **说·通用流式（tts）**：`speak_stream(text, …)` 异步迭代 `(bytes, mime)`；`TtsEngine` 主备回退链
  （默认 `edge-direct` → `volc-plan-tts` → `mimo_tts`）、流式能力裁决、情绪（emotion）映射、分句、hooks。
- **说·音色（voice）**：八声线（`voice-mode`）TTS，保持 0.4.0 行为；provider 主备 `mimo-clone` → `edge`
  （备用 `mimo`）；0.5.0 **schema key 全部英文 id**，旧中文 key 报错并提示新名。
- **门面**：`from voice_skill import Listener, Voice, create_vad, create_asr`；三模块各自独立入口仍是主入口，
  门面只做惰性转发，互不拉起对方重依赖。

---

## 2. 安装 / extras

基础依赖（裸安装）= **`PyYAML>=6`**（三模块默认配置 YAML 解析）。其余按 extras 选装：

| extras | 安装命令 | 内容 | 适用 |
|--------|----------|------|------|
| `speak` | `pip install -e ".[speak]"` | `openai`（MiMo 克隆）、`edge-tts` | 只要音色 / `voice-bff` |
| `tts` | `pip install -e ".[tts]"` | `aiohttp>=3.9`、`edge-tts` | 通用流式说（cloud providers / edge） |
| `listen` | `pip install -e ".[listen]"` | `numpy>=1.24`、`aiohttp>=3.9` | 听侧基础：VAD / 音频帧 / 火山云 ASR |
| `listen-local` | `pip install -e ".[listen-local]"` | `numpy>=1.24`、`sherpa-onnx>=2.0.1` | 本地 ASR：`sensevoice`、`x-asr` |
| `asr-whisper` | `pip install -e ".[asr-whisper]"` | `faster-whisper`（预留，0.5.0 未接入 provider） | 后续版本 |
| `all` | `pip install -e ".[all]"` | `numpy` + `aiohttp` + `sherpa-onnx` + `openai` + `edge-tts` | 三模块全要 |

- `import voice_skill` 只导门面与纯 stdlib，不 import `yaml` / `numpy` / `aiohttp` / `openai` / `edge_tts`；
  `import voice_skill.tts` 也不 import `aiohttp` / `edge_tts`（provider 方法内懒加载）。
- 可选依赖缺失**不静默**：抛 `MissingDependencyError`（`RuntimeError` 子类），文案含 `pip install 'voice-skill[extras]'` 提示。

**宿主消费**（打 tag 后按需写 extras）：

```
voice-skill[all] @ git+ssh://git@github.com/jasonjkj/voice-tts.git@v0.5.0
# 或只听：voice-skill[listen] @ git+ssh://git@github.com/jasonjkj/voice-tts.git@v0.5.0
# 或只要音色：voice-skill[speak] @ git+ssh://git@github.com/jasonjkj/voice-tts.git@v0.5.0
```

> 版本号以 `pyproject.toml` 与 tag 为准；宿主接线由宿主仓自行更新。

---

## 3. 三模块三配置

包内默认只读真源：`voice_skill/config/{listen,tts,voice}.default.yaml`。

**覆盖链（低 → 高）：**

- `listen` / `tts`：包内默认 YAML → `$VOICE_HOME/<kind>.yaml` → `./<kind>.yaml` → `./<kind>.local.yaml`
  → 显式 env 文件（`ZHIQIU_VOICE_LISTEN_CONFIG` / `ZHIQIU_VOICE_TTS_CONFIG`）→ 显式参数 `config`（dict 或 path）。
- `voice`：`voice.default.yaml` → `$VOICE_HOME/voice-config.json`（JSON 覆盖层，兼容旧路径名；**须 0.5.0 英文 schema**）→ `$VOICE_HOME/voice.yaml`
  → `./voice.yaml` → `./voice.local.yaml` → 旧 `config*.yaml`（skill_root / `VOICE_HOME`）
  → `VOICE_CONFIG_PATH`（最高显式，JSON/YAML 按后缀）→ 显式参数。
  包内不再分发旧 `voice-config.json`；把 0.4.0 旧中文 schema 放进去会报错并提示新英文 id。

**合并与校验：**

- dict 深合并；list **整表替换**；标量覆盖；`null` 置 None。
- `${VAR}` 缺失 **fail-closed**（报键路径 + 来源 + 写法提示）；`${VAR:-}` 缺省为空；`enabled: false` 子树跳过展开与校验。
- 未知键 / **旧中文 schema key** 报错（`ConfigError`）并提示新英文 id；`voice` 预置禁真人名。
- 槽位值为内置名或 `pkg.mod:Class`；模块缺失抛 `MissingDependencyError`。
- 来源追踪：`load_*_config(...).explain()` / `.explain_lines()`；`VOICE_DEBUG_CONFIG=1` 打印。

```python
from voice_skill.config import load_listen_config, load_tts_config, load_voice_config

lc = load_listen_config()                 # LoadedConfig（dict 子类 + .kind / .sources / .explain() / .explain_lines()）
tc = load_tts_config(env={})              # 显式 env 覆盖（空 dict = 不看进程 env）
vc = load_voice_config()
```

**开关（开箱即用 + 可关）：** `listen.enabled` / `listen.echo.enabled` / `listen.barge.enabled` / `listen.asr.enabled`；
`tts.enabled` / `tts.emotion.enabled`（`auto|on|off`）/ 各 provider `enabled`；`voice.active.mode` 等照旧。

---

## 4. 用法

### 4.1 听：`Listener`

```python
from voice_skill import Listener

lst = Listener()                          # 默认 listen 配置；也可传 dict / LoadedConfig
evs = lst.push(frame, barge_guard=False)  # frame: int16 ndarray 20ms@16k；返回 list[ListenEvent]
#   ListenEvent(type="start"|"speech"|"end", pcm=..., text=..., verdict=..., detail=...)
lst.set_playback(True, reference=b"")     # 设备层播放态 + 可选参考音（音频回声槽）
lst.note_ai_sentence("我在呢")             # 登记 AI 最近句子（文本回声过滤）
verdict = lst.judge("嗯？", lane="barge", voice_ms=0)   # 打断/回声/附和判定
text = lst.transcribe(wav_path)           # 指定 wav 走 ASR（asr.enabled=false 时拒绝）
lst.flush(); lst.reset(); lst.explain()
```

- 自定义槽位：`vad.provider` / `asr.provider` / `echo.audio` / `echo.text` / `barge.provider` 可填 `pkg.mod:Class`；
  `examples/echo_provider_example.py` 给出 `SimpleHighPassEchoCanceller` / `NormalizedEchoGate` 示例。
- hooks（同步）：`on_vad_event` / `on_utterance` / `on_barge_verdict` / `on_echo_decision`；
  hook 异常记日志不炸主链；同步入口拒绝 `async def` hook。
- 低层入口仍可用：`from voice_skill import create_vad, create_asr`；
  回声/打断：`voice_skill.listen.echo`（`TextEchoGate` / `create_text_gate` / `create_audio_gate`）、
  `voice_skill.listen.barge`（`BargeJudge` / `classify` / `create_barge` / `Verdict`）。
- **打断判定**：规则优先（回声 / 附和词 / 命令片段），默认阈值与 `listen.default.yaml` 一致。

### 4.2 说·通用流式：`speak_stream`

```python
import asyncio
from voice_skill.tts import speak_stream

async def main():
    async for chunk, mime in speak_stream("睡吧，我在。晚安。"):
        # chunk: bytes（音频片）；mime 跟随数据（audio/mpeg / audio/pcm / …）
        ...

asyncio.run(main())
```

- 参数：`speak_stream(text, *, config=None, mood=None, role=None, voice=None)`。
  - `config`：tts 配置 dict（或 `load_tts_config()`）；`mood`：英文 mood id（如 `tender`），旧中文报错；
  - `role`：仅覆盖 `voice-skill` provider 的 role（默认 `default`），旧中文报错；
  - `voice`：覆盖 speaker（provider 支持时生效）。
- 语义：分句 → 逐句进 `TtsEngine`（主备链 + 流式裁决 + emotion 映射）→ 每片 emit `on_chunk`；失败 emit `on_error`；
  落备用环 emit `on_provider_fallback`；`tts.enabled=false` 报 `ConfigError`。
- 低层：`from voice_skill.tts import create, TtsEngine, stream_synth, clean_for_tts, SentenceSplitter`。
- hooks（`tts.hooks`，可同步或 `async def`）：`on_sentence` / `on_chunk` / `on_provider_fallback` / `on_error`。
- 默认 provider 链：`edge-direct`（免费、整句）→ `volc-plan-tts`（流式，需 `ARK_AGENTPLAN_API_KEY`）
  → `mimo_tts`（需 `MIMO_API_KEY`）；备用环缺密钥只跳过并告警，**现役环 fail-closed**。
- 自定义 TTS provider：
  - `providers_extra` 追加（mapping，或 `[{name: ..., ...}]` list；同名与 `providers` 深合并覆盖），
    不改内置主备链；条目 `type` 可写内置 type（如 `fake` / `edge_tts`）或 `pkg.mod:Class`。
  - `tts.provider` 也可直接写 `pkg.mod:Class`（无注册项时按该槽位现装）。
  - 自定义 provider 类构造接收该条目 dict（与内置 `create(cfg)` 同形），至少提供
    `synthesize` / `synthesize_sync` / `stream_sentence` 之一；能力声明可选 `STREAMING` / `EMOTION` / `MIME`。
    模块/属性缺失或签名不符 fail-closed（`MissingDependencyError` / `ConfigError`）。

### 4.3 说·音色：`voice-bff` / `speak`

```bash
voice-bff --text "睡吧，我在" --voice-mode tender --out /tmp/x.mp3
python3 -m voice_skill.speak --text "去做。我担着。" --voice-mode cold --out /tmp/x.mp3
python3 -m voice_skill.speak --list-voice-modes
python3 -m voice_skill.voice --list-providers
```

```python
from voice_skill import speak

path = speak("亲亲，我在呢", mood="tender")
path = speak("通知你一声", provider="edge")
```

**八声线（`--voice-mode` / `voice_modes` key 均为英文 id）：**

| id | label | rate | pitch | 效果 |
|----|-------|------|-------|------|
| `tender` | 温柔 | +0% | +5Hz | 软、护、轻声细语 |
| `teasing` | 魅惑 | +15% | +8Hz | 克制撩，七分留三分 |
| `sharp` | 清醒 | +0% | -15Hz | 一针见血，直接点破 |
| `cold` | 冷面 | +20% | -20Hz | 果断、命令式、我担着（手动专用） |
| `fierce` | 热烈 | +20% | +5Hz | 热烈直白，不拐弯 |
| `playful` | 俏皮 | +15% | +10Hz | 活泼爱闹，损你是闹你 |
| `deep` | 深沉 | -10% | -10Hz | 话少但每句有分量 |
| `lazy` | 慵懒 | -20% | +0Hz | 拖尾带倦，你有事我第一个到 |

- `--voice-mode` 优先于 `--mood`；不指定时读 `VOICE_MOOD_JSON` 的 `mood_id`（`tender` 等）直连声线，读不到走 `default`。
- **0.5.0 破坏性变更**：`--voice-mode 温柔`、`mood="温柔"`、`role="示例"` 等旧中文值一律报错（退出码 2 / `ConfigError`），
  错误信息给出对应英文 id；中文仅保留在 label / desc / style / notes / 热词等数据字段。
- `voices` 预置 key 全部非真人名：`female_scholar` / `male_deep` / `male_storyteller` / `default` /
  `male_knowledge` / `female_neutral` / `female_neutral_anchor` / `female_companion`（内部 `notes` 原样保留）。
- 角色 id 默认 `default`；`roles`、`providers`、`providers_extra`、`clone_styles` 语义与 0.4.0 相同。
- 全失败抛 `RuntimeError`；空文本抛 `ValueError`；缺 ref 退化 `mimo_clone_tts` 返回 `False`。

### 4.4 糖门面 `Voice`

```python
from voice_skill import Voice

v = Voice()                         # 也可 Voice(listen=..., tts=...)
lst = v.listen()
path = v.speak("睡吧，我在", mood="tender")
async for chunk, mime in v.speak_stream("晚安。"):
    ...
```

---

## 5. 槽位 / hooks 契约

- **listen 槽位**（`vad.provider` / `asr.provider` / `echo.audio.provider` / `echo.text.provider` / `barge.provider`）：
  值为内置名或 `pkg.mod:Class`。类须可**无参实例化**（可带默认参数，构造时不注入配置 dict）；函数/实例原样使用。
  块内既有字段（如 `echo.text.min_chars` / `recent_sentences`）由内置槽读取；自定义槽自行管理默认值。
- **tts 自定义 provider**（`providers_extra` 条目 `type` 或 `provider` 直写 `pkg.mod:Class`）：
  类构造**接收 provider 条目 dict**（`__init__(self, cfg)`），实现 `synthesize` / `synthesize_sync` / `stream_sentence` 之一。
- 同步 listen hooks：函数签名 `def hook(**kwargs)`；tts hooks 可 `async def hook(**kwargs)`。
- 配置里引用的模块/属性不存在：格式错/属性缺失抛 `ConfigError`；模块缺依赖抛 `MissingDependencyError`（带 extras 提示）。
- 设备层 `PlaybackGate` 协议定义在 `voice_skill/listen/echo/gate.py`（`voice_skill.listen.vad.base` 兼容重导出）：
  只约定 `set_playback(playing: bool)`；`reference`（当前播放 TTS 音频）由 `Listener.set_playback(playing, reference=None)`
  接收并交给音频回声槽。Android Kotlin AEC / 音频路由不随包分发。

---

## 6. 环境变量

| 变量 | 作用 | 缺省 |
|------|------|------|
| `VOICE_HOME` | 配置/数据根（配置覆盖、`refs/`、`out/`） | 包目录 |
| `VOICE_MOOD_JSON` | 当日情绪 JSON 路径（`mood.mood_id` 定声线） | 空 → `default` |
| `VOICE_CONFIG_PATH` | 显式 voice 配置路径（voice 链最高显式层；JSON/YAML 按后缀） | 未设 |
| `VOICE_CACHE` | voice 输出目录覆盖 | `VOICE_HOME/out/` |
| `VOICE_DOTENV` | 显式 `.env`（含 `MIMO_API_KEY`） | 未设 |
| `MIMO_API_KEY` | MiMo 主线 key；显式置空 = 强制禁用 | env → `VOICE_HOME/.env` → 包目录向上 3 层 → `~/.config/voice-skill/.env` |
| `ARK_AGENTPLAN_API_KEY` | 火山 `volc-plan-tts` key（缺省为空） | 未设 |
| `ZHIQIU_VOICE_LISTEN_CONFIG` | 显式 listen 配置文件 | 未设 |
| `ZHIQIU_VOICE_TTS_CONFIG` | 显式 tts 配置文件 | 未设 |
| `ZHIQIU_VOICE_LISTEN_*` | 听侧调试/日志/模型根 | 关 / 未设 |
| `ZHIQIU_VOICE_LOG_FILE` | 运行日志滚动文件 | 未设（只控制台） |
| `VOICE_DEBUG_CONFIG` | 配置来源 explain 打印 | 关 |

---

## 7. 测试与冒烟

```bash
python3 -m pytest tests/ -q          # 离线单测全绿（0 failed / 0 error）
python3 -m voice_skill.speak --list-voice-modes
python3 -m voice_skill.voice --list-providers
```

- 单测离线、不触网、不碰 `~/.config/voice-skill`；真合成（需 key/网络）不纳入硬门槛。
- 完整冒烟以本仓 `tests/` 与 README 命令为准。

---

## 8. 边界 / 已知缺口（0.5.0）

- 本仓纯 Python；**不做 Android / Kotlin / Gradle**，设备层回声消除与音频路由由调用方实现 `PlaybackGate` + 回声槽接入。
- 本批只改本仓，**不改 `host-app`**（宿主 shim / 切包 / 依赖 tag 更新记 backlog）。
- `faster-whisper` provider 尚未实现（`[asr-whisper]` 预留，配置会 fail-closed）。
- tts 暂无独立 CLI（入口 `speak_stream` / `TtsEngine`）；音色仍有 `voice-bff`。
- `listen.barge.mode`、`listen.asr.warmup_on_boot` 为宿主语义兼容字段（本包校验并保留，但运行时不读取；
  宿主侧按原 host-app 逻辑消费 / 调用 `AsrEngine.warmup()`）。
- 真实云端/本地模型合成未纳入自动化冒烟（无 key / 不触网）。

---

## 依赖

- Python >= 3.10；base：`PyYAML>=6`；extras 见 §2。
- 默认克隆主线另需 `ffmpeg`（提速）与 `MIMO_API_KEY`。

## 更多


- `SKILL.md`：子技能用法速查。


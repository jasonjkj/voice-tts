"""Paradee TTS worker（被 .local/paradee-venv 的 CPython 3.12 拉起，stdio 行式 JSON）。

宿主服务跑 3.13，Paradee 依赖（misaki/espeak）只在 3.12 验证过；用常驻子进程隔离，
避免把 3.12 的 wheel 塞进主环境。协议见 tts/providers/paradee.py。
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
from pathlib import Path


def _emit(obj: dict) -> None:
    sys.stdout.write(json.dumps(obj, ensure_ascii=False) + "\n")
    sys.stdout.flush()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--voice", default="zh")
    args = ap.parse_args()

    model_dir = Path(args.model_dir).expanduser().resolve()
    os.environ.setdefault("PARADEE_ZH_EN_BACKEND", "espeak")
    sys.path.insert(0, str(model_dir))

    real_stdout = sys.stdout
    sys.stdout = sys.stderr
    try:
        import numpy as np
        from paradee_zh import ParadeeZhEn

        tts = ParadeeZhEn(str(model_dir / "paradee_int8.onnx"),
                          str(model_dir / "config.json"))
    finally:
        sys.stdout = real_stdout
    _emit({"type": "ready", "sr": int(tts.sample_rate)})

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req: dict = {}
        try:
            req = json.loads(line)
            wav = tts(str(req.get("text") or ""),
                      voice=req.get("voice") or args.voice)
            pcm = (np.clip(wav, -1, 1) * 32767).astype("<i2").tobytes()
            _emit({"id": req.get("id"), "ok": True, "sr": int(tts.sample_rate),
                   "pcm": base64.b64encode(pcm).decode("ascii")})
        except Exception as e:
            _emit({"id": req.get("id"), "ok": False,
                   "error": f"{type(e).__name__}: {e}"})
    return 0


if __name__ == "__main__":
    sys.exit(main())

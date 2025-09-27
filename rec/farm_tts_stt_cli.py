# PRAIME-SUMMARISE/rec/farm_tts_stt_cli.py
# -*- coding: utf-8 -*-
"""
Farm Q&A — ElevenLabs TTS + HF STT CLI (integrated to PRAIME-SUMMARISE)
- 프로그램 시작 시 녹음 여부 Y/N (EOF/비대화형 대비)
- TTS로 질문 낭독 → 마이크 답변 → HF STT 텍스트 변환 → CSV 저장
- 세션별(ID001, ID002, ...) 폴더 생성 및 qa.csv 누적
- 무음(에너지 기반) 감지로 답변 종료

[프로젝트 통합]
- .env: 상위 루트(PRAIME-SUMMARISE/.env)에서 로드(override=True, UTF-8)
- CSV: 상위 루트(PRAIME-SUMMARISE/stt_csv/IDxxx/qa.csv)에 저장
"""

import os
import re
import csv
import time
import math
import queue
import signal
import pathlib
from dataclasses import dataclass
from typing import Tuple, List

import numpy as np
import requests
import sounddevice as sd
from dotenv import load_dotenv

# HF transformers (ASR)
import torch
from transformers import pipeline

# -----------------------------
# 경로/환경 설정
# -----------------------------
SCRIPT_PATH = pathlib.Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[1]           # PRAIME-SUMMARISE/
REC_DIR = SCRIPT_PATH.parent                    # PRAIME-SUMMARISE/rec/
ENV_PATH = PROJECT_ROOT / ".env"                # PRAIME-SUMMARISE/.env
STT_CSV_DIR = PROJECT_ROOT / "stt_csv"          # PRAIME-SUMMARISE/stt_csv/

# .env 로드 (상위 루트, override + UTF-8)  ★ 핵심 수정
_loaded = load_dotenv(dotenv_path=str(ENV_PATH), override=True, encoding="utf-8")

def _mask(s: str, keep: int = 4) -> str:
    if not s:
        return ""
    return ("*" * max(0, len(s) - keep)) + s[-keep:]

print(f"[경로] PROJECT_ROOT = {PROJECT_ROOT}")
print(f"[경로] ENV_PATH     = {ENV_PATH} (loaded={_loaded})")

# 환경 변수 읽기
ELEVEN_API_KEY   = os.getenv("ELEVENLABS_API_KEY", "").strip()
ELEVEN_VOICE_ID  = os.getenv("ELEVENLABS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM").strip()
ELEVEN_MODEL_ID  = os.getenv("ELEVENLABS_MODEL_ID", "eleven_multilingual_v2").strip()

HF_STT_MODEL_ID  = os.getenv("HF_STT_MODEL_ID", "openai/whisper-small").strip()
HF_TOKEN         = os.getenv("HF_TOKEN", "").strip()
STT_LANGUAGE     = os.getenv("STT_LANGUAGE", "ko").strip().lower()  # ""이면 자동 감지
STT_TASK         = os.getenv("STT_TASK", "transcribe").strip().lower()  # transcribe|translate
FORCE_DECODER_IDS_OFF = os.getenv("FORCE_DECODER_IDS_OFF", "true").strip().lower() in ("1","true","yes")


SAMPLE_RATE      = int(os.getenv("SAMPLE_RATE", "16000"))
MAX_DURATION_SEC = float(os.getenv("MAX_DURATION_SEC", "20"))
SILENCE_DURATION = float(os.getenv("SILENCE_DURATION_SEC", "1.2"))
SILENCE_THRESH   = float(os.getenv("SILENCE_THRESHOLD", "0.012"))
AUTO_START       = os.getenv("AUTO_START", "").strip().lower()  # "yes"|"no"|""(묻기)

# 로드 확인 로그 (비밀값은 마스킹)
print(f"[체크] ELEVENLABS_API_KEY 존재={bool(ELEVEN_API_KEY)} ({_mask(ELEVEN_API_KEY)})")
print(f"[체크] ELEVENLABS_VOICE_ID={ELEVEN_VOICE_ID}")
print(f"[체크] HF_STT_MODEL_ID={HF_STT_MODEL_ID}")
print(f"[경로] STT_CSV_DIR  = {STT_CSV_DIR}")

# CSV 저장 루트(세션 폴더 기준)
SESSIONS_DIR = STT_CSV_DIR  # PRAIME-SUMMARISE/stt_csv/IDxxx/qa.csv

# -----------------------------
# 질문 템플릿 (TTS로 낭독할 문장, CSV에는 축약 레이블 저장)
# -----------------------------
QUESTIONS: List[Tuple[str, str]] = [
    ("재배지", "질문 1. 재배지는 어디신가요?"),
    ("작물",   "질문 2. 작물은 무엇인가요?"),
    ("작업",   "질문 3. 어떤 작업을 진행하셨나요?"),
    ("농약",   "질문 4. 농약은 어떤 것을 사용하셨나요?"),
    ("비료",   "질문 5. 비료는 어떤 것을 사용하셨나요?"),
    ("메모",   "질문 6. 그 밖에 메모하실 말씀이 있다면 편하게 말씀해 주세요."),
]

# -----------------------------
# 유틸
# -----------------------------
def ensure_dir(path: pathlib.Path):
    path.mkdir(parents=True, exist_ok=True)

def next_session_id(base: pathlib.Path) -> str:
    """
    stt_csv/ID001, ID002 ... 중 다음 ID 반환
    """
    ensure_dir(base)
    max_n = 0
    for p in base.glob("ID*"):
        m = re.match(r"ID(\d{3,})$", p.name)
        if m:
            n = int(m.group(1))
            if n > max_n:
                max_n = n
    return f"ID{max_n+1:03d}"

# -----------------------------
# 안전한 Y/N 입력 (EOF/비대화형 대응)  ★ 추가
# -----------------------------
def prompt_yes_no(msg: str, default: str = "y") -> bool:
    """
    - AUTO_START 환경변수 우선: "yes"/"y" → True, "no"/"n" → False
    - 표준입력이 비대화형이거나 EOFError 발생 시 default 사용
    """
    if AUTO_START in ("yes", "y"):
        print("[알림] AUTO_START=yes → 사용자 입력 없이 진행합니다.")
        return True
    if AUTO_START in ("no", "n"):
        print("[알림] AUTO_START=no  → 사용자 입력 없이 취소합니다.")
        return False

    if not os.isatty(0):  # stdin이 TTY 아님
        print("[알림] 비대화형 표준입력 감지 → 기본값으로 진행합니다.")
        return default.lower() in ("y", "yes")

    try:
        resp = input(msg).strip().lower()
        return resp in ("y", "yes")
    except EOFError:
        print("[알림] EOF 입력 감지 → 기본값으로 진행합니다.")
        return default.lower() in ("y", "yes")

# -----------------------------
# ElevenLabs TTS (PCM 16k) → 재생
# -----------------------------
def tts_play(text: str):
    """
    ElevenLabs REST API로 PCM_16000 스트림을 받아 바로 재생합니다.
    - 외부 의존(ffmpeg) 없이 sounddevice로 재생 가능
    """
    if not ELEVEN_API_KEY:
        print("[경고] ELEVENLABS_API_KEY가 설정되지 않아 TTS 대신 콘솔 출력만 합니다.")
        print(f"[TTS 대체] {text}")
        return

    url = f"https://api.elevenlabs.io/v1/text-to-speech/{ELEVEN_VOICE_ID}/stream"
    headers = {
        "xi-api-key": ELEVEN_API_KEY,
        "accept": "audio/wav",
        "Content-Type": "application/json",
    }
    payload = {
        "text": text,
        "model_id": ELEVEN_MODEL_ID,
        "voice_settings": {"stability": 0.5, "similarity_boost": 0.75},
    }
    params = {"optimize_streaming_latency": 3, "output_format": "pcm_16000"}

    try:
        with requests.post(url, headers=headers, json=payload, params=params, stream=True, timeout=60) as r:
            r.raise_for_status()
            buf = bytearray()
            for chunk in r.iter_content(chunk_size=4096):
                if chunk:
                    buf.extend(chunk)
            # 16-bit PCM → float32 [-1,1] → 재생
            pcm = np.frombuffer(buf, dtype=np.int16).astype(np.float32) / 32768.0
            if pcm.size == 0:
                print("[경고] TTS 오디오가 비었습니다. 콘솔로 대체합니다.")
                print(f"[TTS 대체] {text}")
                return
            sd.play(pcm, samplerate=16000)
            sd.wait()
    except requests.HTTPError as e:
        print(f"[TTS HTTP 오류] {e} — 콘솔 출력 대체: {text}")
        print(f"[TTS 대체] {text}")
    except Exception as e:
        print(f"[TTS 오류] {e} — 콘솔 출력 대체: {text}")
        print(f"[TTS 대체] {text}")

# -----------------------------
# 마이크 녹음: 무음 기반 자동 종료
# -----------------------------
@dataclass
class RecordConfig:
    sample_rate: int = SAMPLE_RATE
    max_duration_sec: float = MAX_DURATION_SEC
    silence_duration_sec: float = SILENCE_DURATION
    silence_threshold: float = SILENCE_THRESH  # RMS 임계값 (대략 0.01~0.02 권장)

def record_until_silence(cfg: RecordConfig) -> np.ndarray:
    """
    - 사용자가 말하기 시작할 때까지 대기
    - 말이 시작되면 녹음 시작
    - 이후 무음이 cfg.silence_duration_sec 지속되면 종료
    - 최대 cfg.max_duration_sec 초를 넘으면 강제 종료
    반환: float32 [-1, 1] 모노 파형
    """
    q_audio = queue.Queue()
    rec = []

    blocksize = int(cfg.sample_rate * 0.2)  # 200ms
    silence_blocks_needed = math.ceil(cfg.silence_duration_sec / (blocksize / cfg.sample_rate))

    started = False
    silent_counter = 0
    total_blocks = 0
    max_blocks = math.ceil(cfg.max_duration_sec / (blocksize / cfg.sample_rate))

    def _callback(indata, frames, time_info, status):
        if status:
            pass
        q_audio.put(indata.copy())

    with sd.InputStream(
        channels=1,
        samplerate=cfg.sample_rate,
        dtype="float32",
        blocksize=blocksize,
        callback=_callback,
    ):
        while total_blocks < max_blocks:
            try:
                block = q_audio.get(timeout=2.0)
            except queue.Empty:
                continue

            total_blocks += 1
            rms = float(np.sqrt(np.mean(block**2)) + 1e-9)

            if not started:
                rec.append(block)
                if rms >= cfg.silence_threshold:
                    started = True
                    silent_counter = 0
            else:
                rec.append(block)
                if rms < cfg.silence_threshold:
                    silent_counter += 1
                    if silent_counter >= silence_blocks_needed:
                        break
                else:
                    silent_counter = 0

    if not rec:
        return np.zeros((0,), dtype=np.float32)
    audio = np.concatenate(rec, axis=0).reshape(-1).astype(np.float32)
    return np.clip(audio, -1.0, 1.0)

# -----------------------------
# HF STT 파이프라인
# -----------------------------
def build_asr_pipeline():
    """
    HF transformers ASR 파이프라인 빌드
    - Whisper 대형 모델에서 권장되는 방식: generate_kwargs로 task/language 지정
    - 경고 억제: forced_decoder_ids 비활성화(옵션)
    """
    device = 0 if torch.cuda.is_available() else -1
    # GPU면 fp16으로 VRAM 절약, CPU면 fp32
    torch_dtype = torch.float16 if (device == 0) else torch.float32

    kwargs = {
        "task": "automatic-speech-recognition",
        "model": HF_STT_MODEL_ID,
        "device": device,
        "chunk_length_s": 30,
        "return_timestamps": False,
        "torch_dtype": torch_dtype,
    }
    if HF_TOKEN:
        kwargs["use_auth_token"] = HF_TOKEN

    # Whisper 신방식: 언어/태스크를 generate_kwargs로 지정
    generate_kwargs = {"task": STT_TASK}
    if STT_LANGUAGE:  # 비어있지 않으면 고정
        generate_kwargs["language"] = STT_LANGUAGE

    print(f"[STT] 모델 로드: {HF_STT_MODEL_ID} (device={device}, dtype={torch_dtype})")
    print(f"[STT] generate_kwargs: {generate_kwargs}")

    asr = pipeline(**kwargs, generate_kwargs=generate_kwargs)

    # 경고 억제: 과거 방식의 forced_decoder_ids가 세팅돼 있으면 끄기
    try:
        if FORCE_DECODER_IDS_OFF:
            if hasattr(asr.model, "generation_config"):
                asr.model.generation_config.forced_decoder_ids = None
            if hasattr(asr.model, "config"):
                asr.model.config.forced_decoder_ids = None
            print("[STT] forced_decoder_ids = None (경고 억제)")
    except Exception as e:
        print(f"[STT] forced_decoder_ids 조정 중 무시 가능한 오류: {e}")

    return asr


def transcribe_numpy(asr, audio: np.ndarray, sr: int) -> str:
    if audio.size == 0:
        return ""
    out = asr({"raw": audio, "sampling_rate": sr})
    if isinstance(out, dict) and "text" in out:
        return out["text"].strip()
    return str(out).strip()

# -----------------------------
# CSV 저장
# -----------------------------
def append_csv(csv_path: pathlib.Path, rows: List[Tuple[str, str]]):
    is_new = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        if is_new:
            writer.writerow(["question", "answer"])
        for q, a in rows:
            writer.writerow([q, a])

# -----------------------------
# 메인
# -----------------------------
def main():
    print("\n[알림] 프로그램을 시작합니다.")

    # 시작 안내 (TTS + 안전 입력)
    tts_play("프로그램을 시작합니다. 녹음하시겠습니까? 계속하려면 Y, 취소하려면 N을 눌러 주세요.")
    if not prompt_yes_no("녹음하시겠습니까? (Y/N): ", default="y"):
        print("작업을 취소합니다.")
        return

    # 세션 생성 (PRAIME-SUMMARISE/stt_csv/IDxxx/qa.csv)
    sess_id = next_session_id(SESSIONS_DIR)
    sess_dir = SESSIONS_DIR / sess_id
    ensure_dir(sess_dir)
    csv_path = sess_dir / "qa.csv"
    print(f"[세션] {sess_id}를 시작합니다. 결과는 {csv_path} 에 저장됩니다.\n")

    # STT 준비
    asr = build_asr_pipeline()

    try:
        for short_label, spoken_question in QUESTIONS:
            # 질문 안내
            print(f"\n[질문] {spoken_question}")
            tts_play(spoken_question)
            time.sleep(0.2)

            # 답변 녹음
            print("말씀해 주세요. 무음이 잠시 지속되면 자동으로 종료됩니다.")
            audio = record_until_silence(
                RecordConfig(
                    sample_rate=SAMPLE_RATE,
                    max_duration_sec=MAX_DURATION_SEC,
                    silence_duration_sec=SILENCE_DURATION,
                    silence_threshold=SILENCE_THRESH
                )
            )
            if audio.size == 0:
                print("[경고] 음성이 감지되지 않았습니다. 해당 항목은 빈 값으로 저장됩니다.")
                answer_text = ""
            else:
                # STT
                print("[STT] 음성을 인식 중...")
                answer_text = transcribe_numpy(asr, audio, SAMPLE_RATE)
                print(f"[인식 결과] {answer_text}")

            # CSV 저장
            append_csv(csv_path, [(short_label, answer_text)])

        print(f"\n[완료] 세션 {sess_id}의 답변이 저장되었습니다: {csv_path}")

    except KeyboardInterrupt:
        print("\n[중단] 사용자에 의해 중단되었습니다. 지금까지의 응답은 CSV에 저장되었습니다.")
    except Exception as e:
        print(f"\n[오류] {e}")
        print("지금까지의 응답은 CSV에 저장되었을 수 있습니다.")

if __name__ == "__main__":
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    main()

# PRAIME-SUMMARISE/rec/farm_tts_stt_cli.py
# -*- coding: utf-8 -*-
"""
Farm Q&A — ElevenLabs TTS + Whisper large-v3 STT (robust built-in preprocess, no temp files)
- 시작 시 Y/N(EOF/비대화형 안전) → TTS 질문 → 마이크 답변 → (전처리) → STT → CSV 저장
- 세션별(ID001, ...) 결과를 PRAIME-SUMMARISE/stt_csv/IDxxx/qa.csv로 저장
- 외부 패키지(librosa/noisereduce/webrtcvad)가 없으면 내장 알고리즘으로 자동 대체
- 오디오 파일은 생성하지 않음(메모리 내 처리)

.env 권장(필요 시만)
-------------------
HF_STT_MODEL_ID=openai/whisper-large-v3
STT_LANGUAGE=ko
STT_TASK=transcribe
FORCE_DECODER_IDS_OFF=true

# 내장/외부 전처리 토글
PRE_NOISE_REDUCE=1
PRE_NR_BUILTIN=1
NR_NOISE_SECS=0.30
NR_ALPHA=1.0
NR_FLOOR=0.1

PRE_VAD_LEVEL=2
PRE_VAD_BUILTIN=1
VAD_FRAME_MS=20
VAD_HOP_MS=10
VAD_REL_DB=12
VAD_ABS_DB=
VAD_PAD_MS=200

PRE_COMPRESS=1
COMP_THRESHOLD_DB=-20
COMP_RATIO=4.0
COMP_ATTACK_MS=5
COMP_RELEASE_MS=100

AUTO_START=yes
ELEVENLABS_API_KEY=...
ELEVENLABS_VOICE_ID=21m00Tcm4TlvDq8ikWAM
ELEVENLABS_MODEL_ID=eleven_multilingual_v2
SAMPLE_RATE=16000
MAX_DURATION_SEC=20
SILENCE_DURATION_SEC=1.2
SILENCE_THRESHOLD=0.012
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
from typing import Tuple, List, Optional

import numpy as np
import requests
import sounddevice as sd
from dotenv import load_dotenv

# HF transformers (ASR)
import torch
from transformers import pipeline

# --- Optional deps (graceful fallback) ---
try:
    import librosa
    HAVE_LIBROSA = True
except Exception:
    HAVE_LIBROSA = False

try:
    import noisereduce as nr
    HAVE_NR = True
except Exception:
    HAVE_NR = False

try:
    import webrtcvad
    HAVE_VAD = True
except Exception:
    HAVE_VAD = False


# -----------------------------
# 경로/환경 설정
# -----------------------------
SCRIPT_PATH = pathlib.Path(__file__).resolve()
PROJECT_ROOT = SCRIPT_PATH.parents[1]           # PRAIME-SUMMARISE/
REC_DIR = SCRIPT_PATH.parent                    # PRAIME-SUMMARISE/rec/
ENV_PATH = PROJECT_ROOT / ".env"                # PRAIME-SUMMARISE/.env
STT_CSV_DIR = PROJECT_ROOT / "stt_csv"          # PRAIME-SUMMARISE/stt_csv/

_loaded = load_dotenv(dotenv_path=str(ENV_PATH), override=True, encoding="utf-8")

def _mask(s: str, keep: int = 4) -> str:
    if not s:
        return ""
    return ("*" * max(0, len(s) - keep)) + s[-keep:]

print(f"[경로] PROJECT_ROOT = {PROJECT_ROOT}")
print(f"[경로] ENV_PATH     = {ENV_PATH} (loaded={_loaded})")

# 환경 변수
ELEVEN_API_KEY   = os.getenv("ELEVENLABS_API_KEY", "").strip()
ELEVEN_VOICE_ID  = os.getenv("ELEVENLABS_VOICE_ID", "21m00Tcm4TlvDq8ikWAM").strip()
ELEVEN_MODEL_ID  = os.getenv("ELEVENLABS_MODEL_ID", "eleven_multilingual_v2").strip()

HF_STT_MODEL_ID  = os.getenv("HF_STT_MODEL_ID", "openai/whisper-large-v3").strip()
HF_TOKEN         = os.getenv("HF_TOKEN", "").strip()
STT_LANGUAGE     = os.getenv("STT_LANGUAGE", "ko").strip().lower()       # ""이면 자동 감지
STT_TASK         = os.getenv("STT_TASK", "transcribe").strip().lower()   # transcribe|translate
FORCE_DECODER_IDS_OFF = os.getenv("FORCE_DECODER_IDS_OFF", "true").strip().lower() in ("1","true","yes")

SAMPLE_RATE      = int(os.getenv("SAMPLE_RATE", "16000"))
MAX_DURATION_SEC = float(os.getenv("MAX_DURATION_SEC", "20"))
SILENCE_DURATION = float(os.getenv("SILENCE_DURATION_SEC", "1.2"))
SILENCE_THRESH   = float(os.getenv("SILENCE_THRESHOLD", "0.012"))
AUTO_START       = os.getenv("AUTO_START", "").strip().lower()           # "yes"|"no"|""(묻기)

# 전처리 토글/파라미터
PRE_NOISE_REDUCE   = os.getenv("PRE_NOISE_REDUCE", "1").strip() in ("1","true","yes")
PRE_NR_BUILTIN     = os.getenv("PRE_NR_BUILTIN", "1").strip() in ("1","true","yes")
NR_NOISE_SECS      = float(os.getenv("NR_NOISE_SECS", "0.30"))
NR_ALPHA           = float(os.getenv("NR_ALPHA", "1.0"))
NR_FLOOR           = float(os.getenv("NR_FLOOR", "0.1"))

PRE_VAD_LEVEL      = int(os.getenv("PRE_VAD_LEVEL", "2"))                # webrtcvad용
PRE_VAD_BUILTIN    = os.getenv("PRE_VAD_BUILTIN", "1").strip() in ("1","true","yes")
VAD_FRAME_MS       = int(os.getenv("VAD_FRAME_MS", "20"))
VAD_HOP_MS         = int(os.getenv("VAD_HOP_MS", "10"))
VAD_REL_DB         = float(os.getenv("VAD_REL_DB", "12"))
VAD_ABS_DB_RAW     = os.getenv("VAD_ABS_DB", "").strip()
VAD_ABS_DB         = None if VAD_ABS_DB_RAW == "" else float(VAD_ABS_DB_RAW)
VAD_PAD_MS         = int(os.getenv("VAD_PAD_MS", "200"))

PRE_COMPRESS       = os.getenv("PRE_COMPRESS", "1").strip() in ("1","true","yes")
COMP_THRESHOLD_DB  = float(os.getenv("COMP_THRESHOLD_DB", "-20"))
COMP_RATIO         = float(os.getenv("COMP_RATIO", "4.0"))
COMP_ATTACK_MS     = float(os.getenv("COMP_ATTACK_MS", "5"))
COMP_RELEASE_MS    = float(os.getenv("COMP_RELEASE_MS", "100"))

print(f"[체크] ELEVENLABS_API_KEY 존재={bool(ELEVEN_API_KEY)} ({_mask(ELEVEN_API_KEY)})")
print(f"[체크] HF_STT_MODEL_ID={HF_STT_MODEL_ID} | STT_LANGUAGE={STT_LANGUAGE or '(auto-detect)'} | STT_TASK={STT_TASK}")
print(f"[체크] 전처리: noise={PRE_NOISE_REDUCE} (builtin={PRE_NR_BUILTIN}) vad_builtin={PRE_VAD_BUILTIN} vad_level={PRE_VAD_LEVEL} compress={PRE_COMPRESS}")
print(f"[경로] STT_CSV_DIR  = {STT_CSV_DIR}")

# CSV 저장 루트(세션 폴더 기준)
SESSIONS_DIR = STT_CSV_DIR  # PRAIME-SUMMARISE/stt_csv/IDxxx/qa.csv


# -----------------------------
# 질문 템플릿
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
    ensure_dir(base)
    max_n = 0
    for p in base.glob("ID*"):
        m = re.match(r"ID(\d{3,})$", p.name)
        if m:
            n = int(m.group(1))
            if n > max_n:
                max_n = n
    return f"ID{max_n+1:03d}"

def prompt_yes_no(msg: str, default: str = "y") -> bool:
    if AUTO_START in ("yes", "y"):
        print("[알림] AUTO_START=yes → 사용자 입력 없이 진행합니다.")
        return True
    if AUTO_START in ("no", "n"):
        print("[알림] AUTO_START=no  → 사용자 입력 없이 취소합니다.")
        return False
    if not os.isatty(0):
        print("[알림] 비대화형 표준입력 감지 → 기본값으로 진행합니다.")
        return default.lower() in ("y", "yes")
    try:
        resp = input(msg).strip().lower()
        return resp in ("y", "yes")
    except EOFError:
        print("[알림] EOF 입력 감지 → 기본값으로 진행합니다.")
        return default.lower() in ("y", "yes")


# -----------------------------
# TTS
# -----------------------------
def tts_play(text: str):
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
# 녹음(무음 기반 자동 종료)
# -----------------------------
@dataclass
class RecordConfig:
    sample_rate: int = SAMPLE_RATE
    max_duration_sec: float = MAX_DURATION_SEC
    silence_duration_sec: float = SILENCE_DURATION
    silence_threshold: float = SILENCE_THRESH  # RMS 임계값 (대략 0.01~0.02 권장)

def record_until_silence(cfg: RecordConfig) -> np.ndarray:
    q_audio = queue.Queue()
    rec = []

    blocksize = int(cfg.sample_rate * 0.2)  # 200ms
    silence_blocks_needed = math.ceil(cfg.silence_duration_sec / (blocksize / cfg.sample_rate))

    started = False
    silent_counter = 0
    total_blocks = 0
    max_blocks = math.ceil(cfg.max_duration_sec / (blocksize / cfg.sample_rate))

    def _callback(indata, frames, time_info, status):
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
# 내장 전처리/보강
# -----------------------------
def peak_normalise(x: np.ndarray, peak: float = 0.98) -> np.ndarray:
    mx = np.max(np.abs(x)) + 1e-9
    return np.clip(x * (peak / mx), -1.0, 1.0)

def noise_reduce_builtin(audio: np.ndarray, sr: int,
                         noise_secs=0.30, frame_ms=20, hop_ms=10,
                         alpha=1.0, floor=0.1) -> np.ndarray:
    """
    내장 스펙트럼 감산: 초반 noise_secs를 소음 프로파일로 추정 후 감산.
    """
    y = audio.astype(np.float32)
    frame = int(sr * frame_ms / 1000.0)
    hop = int(sr * hop_ms / 1000.0)
    if frame < 4: return y
    win = np.hanning(frame).astype(np.float32)

    # 패딩
    pad = (hop - (len(y) - frame) % hop) % hop
    y_pad = np.pad(y, (0, pad), mode="constant")
    n = len(y_pad)
    n_frames = 1 + (n - frame) // hop

    # 노이즈 프레임 수
    noise_len = int(noise_secs * sr)
    noise_frames = max(1, min(n_frames, 1 + (max(noise_len, frame) - frame) // hop))

    # 1-pass: 노이즈 평균 스펙트럼 추정
    noise_mag_acc = None
    for i in range(noise_frames):
        s = i * hop
        seg = y_pad[s:s+frame] * win
        spec = np.fft.rfft(seg)
        mag = np.abs(spec)
        if noise_mag_acc is None:
            noise_mag_acc = mag
        else:
            noise_mag_acc += mag
    noise_mag = noise_mag_acc / float(noise_frames)

    # 2-pass: 감산 + OLA
    out = np.zeros_like(y_pad, dtype=np.float32)
    win_sum = np.zeros_like(y_pad, dtype=np.float32)

    for i in range(n_frames):
        s = i * hop
        seg = y_pad[s:s+frame] * win
        spec = np.fft.rfft(seg)
        mag = np.abs(spec)
        pha = np.angle(spec)

        sub = np.maximum(mag - alpha * noise_mag, floor * noise_mag)
        spec_hat = sub * np.exp(1j * pha)
        seg_hat = np.fft.irfft(spec_hat).real.astype(np.float32) * win

        out[s:s+frame] += seg_hat
        win_sum[s:s+frame] += (win ** 2).astype(np.float32)

    win_sum = np.maximum(win_sum, 1e-6)
    y_hat = out / win_sum
    y_hat = y_hat[:len(y)]
    return np.clip(y_hat, -1.0, 1.0)

def vad_trim_builtin(audio: np.ndarray, sr: int,
                     frame_ms=20, hop_ms=10,
                     rel_db=12.0, abs_db: Optional[float]=None,
                     pad_ms=200) -> np.ndarray:
    """
    내장 에너지 VAD 트리밍: 프레임 에너지가 임계(dBFS) 초과인 구간만 유지.
    """
    y = audio.astype(np.float32)
    frame = int(sr * frame_ms / 1000.0)
    hop = int(sr * hop_ms / 1000.0)
    if frame < 4 or len(y) < frame:
        return y

    # 프레임 에너지(dBFS)
    eps = 1e-9
    frames = []
    for s in range(0, len(y) - frame + 1, hop):
        seg = y[s:s+frame]
        rms = np.sqrt(np.mean(seg**2) + eps)
        db = 20.0 * np.log10(rms + eps)
        frames.append(db)
    eng = np.array(frames, dtype=np.float32)

    if abs_db is not None:
        thr = float(abs_db)
    else:
        median_db = float(np.median(eng))
        thr = median_db - float(rel_db)
        thr = max(-80.0, min(-10.0, thr))

    voiced = eng > thr
    if not np.any(voiced):
        return y

    # 첫/마지막 발화 프레임 → 샘플 인덱스
    idx = np.where(voiced)[0]
    start_f = int(idx[0])
    end_f = int(idx[-1])
    start = max(0, start_f * hop - int(sr * pad_ms / 1000.0))
    end = min(len(y), end_f * hop + frame + int(sr * pad_ms / 1000.0))
    return y[start:end].astype(np.float32)

def compressor(audio: np.ndarray, sr: int,
               threshold_db=-20.0, ratio=4.0, attack_ms=5.0, release_ms=100.0) -> np.ndarray:
    x = audio.copy().astype(np.float32)
    eps = 1e-9
    level = np.maximum(np.abs(x), eps)
    level_db = 20.0 * np.log10(level + eps)

    over_db = np.maximum(level_db - threshold_db, 0.0)
    gain_db = - (1.0 - 1.0/ratio) * over_db
    target_gain = 10.0 ** (gain_db / 20.0)

    a = np.exp(-1.0 / ((attack_ms/1000.0) * sr))
    r = np.exp(-1.0 / ((release_ms/1000.0) * sr))

    g = 1.0
    out = np.zeros_like(x)
    for i in range(len(x)):
        if target_gain[i] < g:
            g = a * g + (1 - a) * target_gain[i]
        else:
            g = r * g + (1 - r) * target_gain[i]
        out[i] = x[i] * g
    return np.clip(out, -1.0, 1.0)


def preprocess_pipeline(audio: np.ndarray, sr: int) -> np.ndarray:
    y = peak_normalise(audio)

    # 1) 노이즈 감소
    if PRE_NOISE_REDUCE:
        used_external = False
        if HAVE_NR and HAVE_LIBROSA:
            try:
                y = nr.reduce_noise(y=y, sr=sr, prop_decrease=0.95, stationary=False, verbose=False)
                used_external = True
                print("[전처리] noisereduce/librosa → 노이즈 감소 적용")
            except Exception as e:
                print(f"[전처리] 외부 NR 실패: {e} → 내장 NR 시도")
        if not used_external and PRE_NR_BUILTIN:
            y = noise_reduce_builtin(y, sr,
                                     noise_secs=NR_NOISE_SECS,
                                     frame_ms=20, hop_ms=10,
                                     alpha=NR_ALPHA, floor=NR_FLOOR)
            print("[전처리] 내장 spectral-subtraction → 노이즈 감소 적용")

    # 2) VAD 트리밍
    used_webrtc = False
    if HAVE_VAD and PRE_VAD_BUILTIN == False:
        # WebRTC VAD는 16 kHz만 허용
        y16, sr16 = y, sr
        if sr != 16000:
            if HAVE_LIBROSA:
                y16 = librosa.resample(y, orig_sr=sr, target_sr=16000).astype(np.float32)
                sr16 = 16000
            else:
                print("[전처리] librosa 없음 → WebRTC VAD는 16kHz 요구. WebRTC VAD 생략")
                sr16 = sr

        if sr16 == 16000:
            y16_v = apply_webrtc_vad(y16, sr16, level=PRE_VAD_LEVEL, frame_ms=30, padding_ms=300)
            # 원 샘플레이트로 복귀
            if sr16 != sr and HAVE_LIBROSA:
                y = librosa.resample(y16_v, orig_sr=sr16, target_sr=sr).astype(np.float32)
            else:
                y = y16_v
            used_webrtc = True
            print("[전처리] WebRTC VAD → 트리밍 적용")

    if not used_webrtc and PRE_VAD_BUILTIN:
        y = vad_trim_builtin(y, sr,
                             frame_ms=VAD_FRAME_MS,
                             hop_ms=VAD_HOP_MS,
                             rel_db=VAD_REL_DB,
                             abs_db=VAD_ABS_DB,
                             pad_ms=VAD_PAD_MS)
        print("[전처리] 내장 에너지 VAD → 트리밍 적용")


    # 3) 어택 완화(컴프레서)
    if PRE_COMPRESS:
        y = compressor(y, sr,
                       threshold_db=COMP_THRESHOLD_DB,
                       ratio=COMP_RATIO,
                       attack_ms=COMP_ATTACK_MS,
                       release_ms=COMP_RELEASE_MS)
        print("[전처리] 어택 완화(컴프레서) 적용")

    return peak_normalise(y)


# -----------------------------
# HF STT 파이프라인
# -----------------------------
def build_asr_pipeline():
    device = 0 if torch.cuda.is_available() else -1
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

    generate_kwargs = {"task": STT_TASK}
    if STT_LANGUAGE:
        generate_kwargs["language"] = STT_LANGUAGE

    print(f"[STT] 모델 로드: {HF_STT_MODEL_ID} (device={device}, dtype={torch_dtype})")
    print(f"[STT] generate_kwargs: {generate_kwargs}")

    asr = pipeline(**kwargs, generate_kwargs=generate_kwargs)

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
    y = preprocess_pipeline(audio, sr)
    out = asr({"raw": y, "sampling_rate": sr})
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
    tts_play("프로그램을 시작합니다. 녹음하시겠습니까? 계속하려면 Y, 취소하려면 N을 눌러 주세요.")
    if not prompt_yes_no("녹음하시겠습니까? (Y/N): ", default="y"):
        print("작업을 취소합니다.")
        return

    sess_id = next_session_id(SESSIONS_DIR)
    sess_dir = SESSIONS_DIR / sess_id
    ensure_dir(sess_dir)
    csv_path = sess_dir / "qa.csv"
    print(f"[세션] {sess_id}를 시작합니다. 결과는 {csv_path} 에 저장됩니다.\n")

    asr = build_asr_pipeline()

    try:
        for short_label, spoken_question in QUESTIONS:
            print(f"\n[질문] {spoken_question}")
            tts_play(spoken_question)
            time.sleep(0.2)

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
                print("[STT] 음성을 인식 중...")
                answer_text = transcribe_numpy(asr, audio, SAMPLE_RATE)
                print(f"[인식 결과] {answer_text}")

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

import os
import librosa
import numpy as np
import noisereduce as nr
import soundfile as sf
import webrtcvad
from pydub import AudioSegment
from pydub.utils import make_chunks

def preprocess_for_stt(input_path, output_path):
    """
    STT 전처리를 위해 오디오 파일에 노이즈 제거, VAD, 어택 완화를 순차적으로 적용합니다.

    Args:
        input_path (str): 처리할 원본 오디오 파일 경로
        output_path (str): 처리 결과를 저장할 파일 경로
    """
    try:
        print(f"🚀 STT 전처리를 시작합니다: {os.path.basename(input_path)}")

        # ------------------------------------------------------------------
        # 1️⃣ 단계: 노이즈 제거 (Noise Reduction)
        # ------------------------------------------------------------------
        # librosa로 오디오 파일 로드
        y, sr = librosa.load(input_path, sr=16000) # VAD를 위해 16kHz로 고정

        # noisereduce 라이브러리를 사용해 노이즈 감소
        reduced_noise_y = nr.reduce_noise(y=y, sr=sr, prop_decrease=0.95, stationary=False)
        print("   ✅ 1단계: 노이즈 제거 완료")

        # ------------------------------------------------------------------
        # 2️⃣ 단계: 음성 구간 검출 (VAD)
        # ------------------------------------------------------------------
        # 처리된 오디오 데이터를 Pydub AudioSegment 객체로 변환
        # Pydub은 16비트 정수형(int16) 데이터를 사용하므로 변환 필요
        int16_y = np.int16(reduced_noise_y * 32767)
        audio_segment = AudioSegment(
            int16_y.tobytes(),
            frame_rate=sr,
            sample_width=2,  # 16비트 = 2바이트
            channels=1
        )

        # VAD 설정 (0: 가장 덜 민감, 3: 가장 민감)
        vad = webrtcvad.Vad(1)
        
        # 30ms 단위로 오디오를 잘라 음성 구간인지 확인
        chunk_duration_ms = 30
        chunks = make_chunks(audio_segment, chunk_duration_ms)
        
        speech_segments = []
        for chunk in chunks:
            # VAD는 특정 프레임 길이(10, 20, 30ms)만 지원
            if len(chunk.raw_data) == int(sr * (chunk_duration_ms / 1000.0) * 2):
                if vad.is_speech(chunk.raw_data, sample_rate=sr):
                    speech_segments.append(chunk)

        if not speech_segments:
            print("   ⚠️ 2단계: 음성 구간을 찾을 수 없습니다. 처리를 중단합니다.")
            return

        # 검출된 음성 구간들을 하나로 합침
        vad_audio = sum(speech_segments, AudioSegment.empty())
        print("   ✅ 2단계: 음성 구간 검출 및 병합 완료")

        # ------------------------------------------------------------------
        # 3️⃣ 단계: 어택 완화 (Attack Smoothing)
        # ------------------------------------------------------------------
        # Dynamic Range Compression을 적용해 갑자기 튀는 소리를 부드럽게 만듦
        # threshold: 압축을 시작할 레벨, ratio: 압축 비율, attack/release: 반응 속도
        smoothed_audio = vad_audio.compress_dynamic_range(
            threshold=-20.0,  # -20dBFS 이상의 소리에 대해
            ratio=4.0,        # 4:1 비율로 압축
            attack=5.0,       # 5ms의 어택 타임
            release=100.0     # 100ms의 릴리즈 타임
        )
        print("   ✅ 3단계: 어택 완화 처리 완료")

        # ------------------------------------------------------------------
        # 4️⃣ 단계: 최종 파일 저장
        # ------------------------------------------------------------------
        smoothed_audio.export(output_path, format="wav")
        print(f"🎉 전처리 완료! 결과가 다음 경로에 저장되었습니다: {output_path}")

    except Exception as e:
        print(f"❌ 오류가 발생했습니다: {e}")

# --- 사용 예시 ---
if __name__ == '__main__':
    # 처리할 원본 녹음 파일 경로
    INPUT_FILE = "path/to/your/audio.wav"
    
    # 전처리된 결과물을 저장할 경로
    OUTPUT_FILE = "path/to/your/preprocessed_audio.wav"

    # 폴더가 없으면 생성
    output_dir = os.path.dirname(OUTPUT_FILE)
    if not os.path.exists(output_dir) and output_dir:
        os.makedirs(output_dir)

    # 함수 실행
    if os.path.exists(INPUT_FILE):
        preprocess_for_stt(INPUT_FILE, OUTPUT_FILE)
    else:
        print(f"원본 파일을 찾을 수 없습니다: {INPUT_FILE}")
        print("INPUT_FILE 변수에 실제 녹음 파일의 전체 경로를 입력해주세요.")
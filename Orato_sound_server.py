# sound_server.py
# Usage: uvicorn Orato_sound_server:app --reload --host 0.0.0.0 --port 8000

import os
import json
import uuid
import subprocess
import shutil
from typing import List, Dict, Tuple
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import PlainTextResponse
import numpy as np
import soundfile as sf
import whisper
import azure.cognitiveservices.speech as speechsdk
import requests  # Gemini 호출용

# ---------------- Config ----------------
UPLOAD_DIR = "uploads"
RESULT_DIR = "results"
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(RESULT_DIR, exist_ok=True)

AZURE_KEY = os.getenv("AZURE_KEY", "__") # Azure 토큰
AZURE_REGION = os.getenv("AZURE_REGION", "koreacentral")
WHISPER_MODEL_NAME = os.getenv("WHISPER_MODEL", "large")
GEMINI_KEY = os.getenv("GEMINI_KEY", "__") # Gemini Key json 파일

# ---------------- Whisper model ----------------
_whisper_model = None
# Whisper 모델을 지연 로딩(lazy loading)하여 최초 1회만 메모리에 적재
# 이후 호출에서는 캐시된 전역(_whisper_model)을 재사용
# WHISPER_MODEL_NAME 환경변수로 모델 크기/종류를 제어
def get_whisper_model():
    global _whisper_model
    if _whisper_model is None:
        print(f"Loading Whisper model '{WHISPER_MODEL_NAME}'...")
        _whisper_model = whisper.load_model(WHISPER_MODEL_NAME)
        print("Whisper loaded.")
    return _whisper_model

# ---------------- WAV utilities ----------------
# 입력 WAV의 채널/샘플레이트/비트깊이를 확인하여
# 16kHz, mono, PCM_16 형식이 아니면 ffmpeg로 변환
# - 이미 조건을 만족하면 원본 경로를 그대로 반환
# - 변환 시 {원본명}_mono16k.wav 파일을 생성해 반환
# - 변환 실패 시 RuntimeError 발생
def ensure_wav_mono16k(in_wav: str) -> str:
    base = os.path.splitext(in_wav)[0]
    out_wav = base + "_mono16k.wav"
    tmp_out = base + "_tmp.wav"

    try:
        info = sf.info(in_wav)
        if info.channels == 1 and info.samplerate == 16000 and info.subtype and "PCM_16" in info.subtype:
            return in_wav
    except Exception:
        pass

    cmd = ["ffmpeg", "-y", "-i", in_wav, "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", tmp_out]
    try:
        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        if os.path.exists(out_wav):
            os.remove(out_wav)
        os.replace(tmp_out, out_wav)
    except subprocess.CalledProcessError as e:
        if os.path.exists(tmp_out):
            os.remove(tmp_out)
        raise RuntimeError(f"ffmpeg 변환 실패: {e.stderr.decode() if e.stderr else str(e)}")
    return out_wav

# 비디오/오디오 입력에서 오디오만 추출하여 16kHz mono PCM_16 WAV로 저장
# - 출력: {입력파일명}_extracted.wav
# - ffmpeg 호출 실패 시 예외 발생
def extract_audio_ffmpeg(input_path: str) -> str:
    base = os.path.splitext(input_path)[0]
    out_wav = base + "_extracted.wav"
    tmp_out = base + "_tmp.wav"
    cmd = ["ffmpeg", "-y", "-i", input_path, "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", tmp_out]
    try:
        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        if os.path.exists(out_wav):
            os.remove(out_wav)
        os.replace(tmp_out, out_wav)
    except subprocess.CalledProcessError as e:
        if os.path.exists(tmp_out):
            os.remove(tmp_out)
        raise RuntimeError(f"ffmpeg audio extract 실패: {e.stderr.decode() if e.stderr else str(e)}")
    return out_wav

# 단일 WAV 파일에서 [start, end] 구간만 잘라낸 16kHz mono PCM_16 WAV를 생성
# - 출력 경로 out_path를 덮어쓰며, 임시 파일을 사용해 원자적으로 교체
def extract_segment_ffmpeg(input_wav: str, start: float, end: float, out_path: str):
    tmp_out = out_path + "_tmp.wav"
    cmd = ["ffmpeg", "-y", "-ss", str(start), "-to", str(end), "-i", input_wav,
           "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", tmp_out]
    try:
        subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
        if os.path.exists(out_path):
            os.remove(out_path)
        os.replace(tmp_out, out_path)
    except subprocess.CalledProcessError as e:
        if os.path.exists(tmp_out):
            os.remove(tmp_out)
        raise RuntimeError(f"ffmpeg segment 추출 실패: {e.stderr.decode() if e.stderr else str(e)}")
    return out_path

# ---------------- Whisper transcription ----------------
# Whisper 모델로 입력 WAV를 전사하고, 전체 문장과 세그먼트 리스트를 반환
# - 반환: (full_text, segments)
#   * full_text: 세그먼트 텍스트를 공백으로 이어붙인 전체 문자열
#   * segments: [{index, start, end, text}, ...]
# - lang_hint로 언어 힌트를 지정(기본 ko)
def whisper_transcribe_segments(wav_path: str, lang_hint: str = "ko") -> Tuple[str, List[Dict]]:
    model = get_whisper_model()
    result = model.transcribe(wav_path, language=lang_hint)
    segments = result.get("segments", []) or []
    segs, texts = [], []
    for i, s in enumerate(segments):
        start = float(s.get("start", 0.0))
        end = float(s.get("end", start))
        text = (s.get("text") or "").strip()
        segs.append({"index": i, "start": start, "end": end, "text": text})
        texts.append(text)
    full_text = " ".join(t for t in texts if t)
    return full_text.strip(), segs

# ---------------- Azure per-segment assessment ----------------
# Azure Speech SDK의 발음 평가(Pronunciation Assessment)를 세그먼트 단위로 수행
# - reference_text: 해당 오디오 세그먼트에 대한 정답 문장
# - 반환: Azure Raw JSON을 파싱한 dict + 메타 정보(_meta: 인식문/사유)
# - 실패 시 raw JSON 파싱 오류 정보를 포함해 반환
def assess_segment_with_azure(segment_wav: str, reference_text: str) -> Dict:
    speech_config = speechsdk.SpeechConfig(subscription=AZURE_KEY, region=AZURE_REGION)
    speech_config.speech_recognition_language = "ko-KR"
    audio_input = speechsdk.AudioConfig(filename=segment_wav)
    pa_config = speechsdk.PronunciationAssessmentConfig(
        reference_text=reference_text,
        grading_system=speechsdk.PronunciationAssessmentGradingSystem.HundredMark,
        granularity=speechsdk.PronunciationAssessmentGranularity.Phoneme,
        enable_miscue=True,
    )
    recognizer = speechsdk.SpeechRecognizer(speech_config=speech_config, audio_config=audio_input)
    pa_config.apply_to(recognizer)
    result = recognizer.recognize_once()
    raw_json = result.properties.get(speechsdk.PropertyId.SpeechServiceResponse_JsonResult)
    parsed = {}
    try:
        if raw_json:
            parsed = json.loads(raw_json)
    except Exception:
        parsed = {"error": "failed_to_parse_raw_json", "raw": raw_json}
    parsed["_meta"] = {"recognized_text": result.text if result.text else "", "reason": str(result.reason)}
    return parsed

# ---------------- Aggregation helpers ----------------
# 세그먼트별 발음 평가 결과를 길이(초) 가중 평균으로 집계해 요약 점수를 계산
# - 입력: segment_results = [{start, end, parsed: {NBest[0].PronunciationAssessment...}}, ...]
# - 반환: {PronScore, AccuracyScore, FluencyScore, CompletenessScore, total_duration_sec, segments_evaluated}
# - 유효 세그먼트가 없거나 길이가 0이면 점수는 None으로 반환
def build_summary_from_segment_results(segment_results: List[Dict]) -> Dict:
    total_time = 0.0
    weighted = {"PronScore": 0.0, "AccuracyScore": 0.0, "FluencyScore": 0.0, "CompletenessScore": 0.0}
    count_valid = 0
    for seg in segment_results:
        start, end = seg["start"], seg["end"]
        dur = max(0.0, end - start)
        total_time += dur
        parsed = seg.get("parsed", {}) or {}
        nbest = parsed.get("NBest") or []
        if not nbest:
            continue
        pa = nbest[0].get("PronunciationAssessment", {}) or {}
        pron = float(pa.get("PronScore", 0.0))
        acc = float(pa.get("AccuracyScore", 0.0))
        flu = float(pa.get("FluencyScore", 0.0))
        comp = float(pa.get("CompletenessScore", 0.0))
        weighted["PronScore"] += pron * dur
        weighted["AccuracyScore"] += acc * dur
        weighted["FluencyScore"] += flu * dur
        weighted["CompletenessScore"] += comp * dur
        count_valid += 1
    summary = {k: (v / total_time) for k, v in weighted.items()} if total_time > 0 and count_valid > 0 else \
        {"PronScore": None, "AccuracyScore": None, "FluencyScore": None, "CompletenessScore": None}
    summary["total_duration_sec"] = total_time
    summary["segments_evaluated"] = count_valid
    return summary

# ---------------- Gemini feedback (corrected) ----------------
from google.oauth2 import service_account
from google.auth.transport.requests import Request

SERVICE_ACCOUNT_FILE = os.path.join(os.path.dirname(__file__), "gen-lang-client-0380581419-6b32b4792d0b.json")

SCOPES = ["https://www.googleapis.com/auth/generative-language"]

# Azure 발음 평가 JSON을 입력으로 받아, Google Generative Language API(Gemini)에
# 서비스 계정 OAuth 토큰으로 요청해 마크다운 피드백 텍스트를 생성
# - 서비스 계정 키 파일 경로: SERVICE_ACCOUNT_FILE
# - 정상 응답 시 후보 0번의 텍스트를 반환, 실패 시 에러 메시지 문자열 반환
def get_gemini_feedback(result_json: Dict) -> str:
    try:
        # 1. 서비스 계정 불러오기 + 스코프 적용
        creds = service_account.Credentials.from_service_account_file(
            SERVICE_ACCOUNT_FILE, scopes=SCOPES
        )
        creds.refresh(Request())
        token = creds.token

        # 2. API 호출 준비
        headers = {"Authorization": f"Bearer {token}"}
        url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.0-flash:generateContent"
        body = {
        "contents": [
            {
                "role": "user",
                "parts": [
                    {
                        "text": (
                            "너는 발음 교정 전문가야.\n\n"
                            "아래 JSON에는 Azure 발음 평가 결과가 들어있어.\n"
                            "- 반드시 JSON의 `PronunciationAssessment`, `NBest`, `ErrorType` 값만을 근거로 피드백을 작성해.\n"
                            "- `full_transcript`(STT 전체 스크립트)는 참고용일 뿐, 절대로 그대로 베끼지 마.\n"
                            "- 출력은 반드시 끝까지 작성하고, 절대로 출력을 중간에 끊지 말 것.\n"
                            "- 동일한 단어가 여러 오류 유형(예: 부정확 발음 + 삽입)을 동시에 가진 경우, "
                            "무조건 **한 줄로 묶어서 요약**하라. (같은 단어를 두 번 이상 출력하지 말 것.)\n"
                            "- 마크다운 형식을 반드시 지켜라.\n"
                            "- 줄바꿈은 `\\n` 대신 실제 줄바꿈을 사용해 사람이 읽기 좋게 작성해.\n"
                            "- 코드블록(```)은 절대 쓰지 마.\n\n"
                            "### 출력 형식:\n"
                            "## 발음 평가 피드백\n\n"
                            "**파일:** {파일 이름}\n"
                            "**UID:** {UID}\n\n"
                            "## 전체 발음 점수\n"
                            "- 종합 점수: {PronScore}\n"
                            "- 정확도 점수: {AccuracyScore}\n"
                            "- 유창성 점수: {FluencyScore}\n"
                            "- 완결성 점수: {CompletenessScore}\n\n"
                            "전반 평가: {총평}\n\n"
                            "## 세부 피드백\n"
                            "{세부 발음 오류 단어와 조언}\n\n"
                            "## 주요 개선 단어\n"
                            "{부정확 발음/누락/삽입 단어들}\n\n"
                            "-------------------\n\n"
                            "JSON 데이터:\n\n"
                            + json.dumps(result_json, ensure_ascii=False, indent=2)
                        )
                    }
                ]
            }
        ],
        "generationConfig": {
            "temperature": 0.7,
            "maxOutputTokens": 8192,
            "topP": 0.8,
            "topK": 40
        }
    }
        # 3. 호출
        resp = requests.post(url, headers=headers, json=body, timeout=30)
        if resp.status_code == 200:
            return resp.json()["candidates"][0]["content"]["parts"][0]["text"]
        else:
            return f"❌ Gemini API error {resp.status_code}: {resp.text}"

    except Exception as e:
        return f"❌ Gemini API exception: {str(e)}"
# ---------------- FastAPI app ----------------
app = FastAPI(title="Pronunciation Assessment + Gemini Feedback")

# 업로드된 미디어 파일을 받아 다음 파이프라인을 실행하는 엔드포인트
# 1) 파일 저장 및 형식 변환(ffmpeg) → 2) 16kHz mono 보장 → 3) Whisper 전사
# 4) 세그먼트별 Azure 발음 평가 → 5) 가중 요약 → 6) 결과 JSON 저장
# 7) Gemini로 마크다운 피드백 생성 → 8) 정리 후 UUID와 피드백 반환
# - 오류 상황에 맞춰 HTTPException으로 상태코드/메시지를 반환
@app.post("/assess_pronunciation_md")
async def assess_pronunciation_md(file: UploadFile = File(...)):
    orig_filename = file.filename
    ext = os.path.splitext(orig_filename)[1].lower()
    uid = str(uuid.uuid4())
    save_path = os.path.join(UPLOAD_DIR, f"{uid}{ext}")
    with open(save_path, "wb") as out_f:
        shutil.copyfileobj(file.file, out_f)

    try:
        # 1. Audio 처리
        if ext in [".mp4", ".mov", ".mkv", ".webm", ".avi"]:
            wav_path = extract_audio_ffmpeg(save_path)
        elif ext in [".wav", ".flac", ".mp3", ".m4a", ".aac", ".ogg"]:
            wav_path = os.path.splitext(save_path)[0] + ".wav"
            tmp_wav = os.path.splitext(save_path)[0] + "_tmp.wav"
            cmd = ["ffmpeg", "-y", "-i", save_path, "-acodec", "pcm_s16le",
                   "-ar", "16000", "-ac", "1", tmp_wav]
            subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True)
            if os.path.exists(wav_path):
                os.remove(wav_path)
            os.replace(tmp_wav, wav_path)
        else:
            raise HTTPException(status_code=415, detail=f"Unsupported file extension: {ext}")

        # 2. Ensure mono16k
        processed_wav = ensure_wav_mono16k(wav_path)

        # 3. Whisper transcription
        full_text, segments = whisper_transcribe_segments(processed_wav, lang_hint="ko")
        if not segments:
            segments = [{"index": 0, "start": 0.0, "end": float(sf.info(processed_wav).duration), "text": full_text}]

        # 4. Azure assessment
        segment_results = []
        for seg in segments:
            idx, start, end, text = seg["index"], seg["start"], seg["end"], seg["text"]
            if not text.strip():
                continue
            seg_wav_path = os.path.join(UPLOAD_DIR, f"{uid}_seg{idx}.wav")
            extract_segment_ffmpeg(processed_wav, start, end, seg_wav_path)
            parsed = assess_segment_with_azure(seg_wav_path, text)
            segment_results.append({"index": idx, "start": start, "end": end, "duration": max(0.0, end - start),
                                    "reference_text": text, "parsed": parsed})
            try:
                os.remove(seg_wav_path)
            except Exception:
                pass

        # 5. Summary
        summary = build_summary_from_segment_results(segment_results)

        # 6. Save result JSON
        result_obj = {"file": orig_filename, "uid": uid, "full_transcript": full_text,
                      "segments": segment_results, "summary": summary}
        result_path = os.path.join(RESULT_DIR, f"{uid}_result.json")
        with open(result_path, "w", encoding="utf-8") as rf:
            json.dump(result_obj, rf, ensure_ascii=False, indent=2)

        # 7. Gemini feedback
        feedback_md = get_gemini_feedback(result_obj)

        # 8. Cleanup
        try:
            if os.path.exists(processed_wav) and processed_wav != wav_path:
                os.remove(wav_path)
        except Exception:
            pass

        # 9. Return Markdown
        # return PlainTextResponse(content=feedback_md, media_type="text/markdown")
        return {"uuid": uid, "feedback_md": feedback_md}

    except subprocess.CalledProcessError as e:
        raise HTTPException(status_code=500, detail=f"ffmpeg error: {e}")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"FastAPI error: {str(e)}")
from __future__ import annotations

import argparse
import json
import queue
import re
import threading
import time
from dataclasses import dataclass
from typing import Optional


@dataclass
class AsrEvent:
    text: str
    lang_hint: str  # "zh" / "en"


class SimpleSpeaker:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.voice_zh: Optional[str] = None
        self.voice_en: Optional[str] = None
        self._prime_voice_cache()

    def _prime_voice_cache(self) -> None:
        import pyttsx3  # type: ignore

        engine = pyttsx3.init()
        self._discover_voices(engine)
        try:
            engine.stop()
        except Exception:
            pass

    def _apply_default_audio_props(self, engine) -> None:
        try:
            engine.setProperty("volume", 1.0)
        except Exception:
            pass
        try:
            # Slightly slower for better intelligibility in noisy rooms.
            engine.setProperty("rate", 175)
        except Exception:
            pass

    def _discover_voices(self, engine) -> None:
        try:
            voices = engine.getProperty("voices")
        except Exception:
            return
        for v in voices:
            text = f"{getattr(v, 'id', '')} {getattr(v, 'name', '')}".lower()
            if self.voice_zh is None and any(k in text for k in ["zh", "chinese", "mandarin"]):
                self.voice_zh = getattr(v, "id", None)
            if self.voice_en is None and any(k in text for k in ["en", "english"]):
                self.voice_en = getattr(v, "id", None)

    def speak(self, text: str, lang: str) -> bool:
        with self.lock:
            import pyttsx3  # type: ignore

            for attempt in range(2):
                engine = None
                try:
                    engine = pyttsx3.init()
                    # Re-discover occasionally in case Windows voice list changes.
                    if attempt == 1:
                        self.voice_zh = None
                        self.voice_en = None
                        self._discover_voices(engine)
                    self._apply_default_audio_props(engine)
                    try:
                        engine.stop()
                    except Exception:
                        pass
                    try:
                        if lang == "zh" and self.voice_zh:
                            engine.setProperty("voice", self.voice_zh)
                        elif lang == "en" and self.voice_en:
                            engine.setProperty("voice", self.voice_en)
                    except Exception:
                        pass
                    engine.say(text)
                    engine.runAndWait()
                    return True
                except Exception:
                    continue
                finally:
                    if engine is not None:
                        try:
                            engine.stop()
                        except Exception:
                            pass
        return False


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Minimal bilingual voice loop for quick validation.")
    p.add_argument("--vosk-model", required=True, help="Chinese Vosk model path.")
    p.add_argument("--vosk-model-en", default="", help="Optional English Vosk model path.")
    p.add_argument("--mic-device", type=int, default=-1, help="Mic device index. -1 means default.")
    p.add_argument("--wake-word", default="小助理,hello", help="Comma-separated wake words.")
    return p.parse_args()


def _norm(text: str) -> str:
    return re.sub(r"[^\w\u4e00-\u9fff]+", "", text.lower())


def _has_keyword(text: str, keywords: list[str]) -> bool:
    t = _norm(text)
    if not t:
        return False
    return any(_norm(k) in t for k in keywords if k)


def _is_explicit_lang_switch(text: str, target: str) -> bool:
    """Stricter switch phrases used while already in a session."""
    t = _norm(text)
    if target == "zh":
        strict = [
            "请说普通话",
            "请你说普通话",
            "我说普通话",
            "我要说普通话",
            "说普通话",
            "用普通话",
            "请说汉语",
            "请你说汉语",
            "speakchinese",
            "pleasespeakchinese",
            "switchtochinese",
            "usechinese",
            "speakmandarin",
        ]
    else:
        strict = [
            "请说英文",
            "请你说英文",
            "我说英文",
            "我要说英文",
            "说英文",
            "用英文",
            "speakenglish",
            "pleasespeakenglish",
            "switchtoenglish",
            "useenglish",
        ]
    # Stricter than plain substring: avoid random noisy hypotheses flipping language.
    # Accept exact match, or short polite wrappers around the core command.
    for k in strict:
        if t == k:
            return True
        if t.startswith(k) and len(t) - len(k) <= 8:
            return True
        if t.endswith(k) and len(t) - len(k) <= 8:
            return True
    return False


def _lang_choice(text: str) -> str:
    zh_alias = [
        "汉语",
        "普通话",
        "国语",
        "普通",
        "普话",
        "普通化",
        "普同话",
        "普通花",
        "请说普通话",
        "请你说普通话",
        "我说普通话",
        "我要说普通话",
        "zhongwen",
        "chinese",
        "speak chinese",
        "please speak chinese",
        "switch to chinese",
        "switch chinese",
        "use chinese",
        "chines",
        "chine",
        "mandarin",
        "mandrin",
        "cn",
    ]
    en_alias = [
        "英文",
        "英语",
        "请说英文",
        "请你说英文",
        "我说英文",
        "我要说英文",
        "english",
        "en",
        "英",
    ]
    if _has_keyword(text, zh_alias):
        return "zh"
    if _has_keyword(text, en_alias):
        return "en"
    return ""


def _is_wake(text: str, wake_words: list[str]) -> bool:
    raw = text.lower()
    t = _norm(text)
    if _has_keyword(text, ["你好", "您好"]):
        return True
    if re.search(r"\bhello\b", raw) or re.search(r"\bhi\b", raw):
        return True
    # Common ASR near-misses for "小助理".
    if _has_keyword(text, ["小助理", "小助手", "小住理", "小助力"]):
        return True
    # Extra fuzzy pattern: e.g. "小手里/小住里/小主力"
    if "小" in t and any(m in t for m in ["助", "手", "住", "主", "术"]) and any(e in t for e in ["理", "里", "力", "立"]):
        return True
    for w in wake_words:
        nw = _norm(w)
        if not nw:
            continue
        # English wake words use whole-word matching; Chinese keep substring.
        if re.search(r"[a-z]", w.lower()):
            if re.search(rf"\b{re.escape(w.lower())}\b", raw):
                return True
        elif nw in t:
            return True
    return False


def _is_wake_for_session(text: str, wake_words: list[str], session_lang: str) -> bool:
    """Language-aware wake policy.
    - zh session: accept only Chinese wake phrases
    - en session: accept only English wake phrases
    - no session: accept both
    """
    raw = text.lower()
    t = _norm(text)
    if session_lang == "en":
        if re.search(r"\bhello\b", raw) or re.search(r"\bhi\b", raw):
            return True
        for w in wake_words:
            wl = w.lower().strip()
            if re.search(r"[a-z]", wl) and re.search(rf"\b{re.escape(wl)}\b", raw):
                return True
        return False
    if session_lang == "zh":
        if _has_keyword(text, ["你好", "您好"]):
            return True
        if _has_keyword(text, ["小助理", "小助手", "小住理", "小助力"]):
            return True
        if "小" in t and any(m in t for m in ["助", "手", "住", "主", "术"]) and any(e in t for e in ["理", "里", "力", "立"]):
            return True
        for w in wake_words:
            nw = _norm(w)
            if nw and not re.search(r"[a-z]", w.lower()) and nw in t:
                return True
        return False
    return _is_wake(text, wake_words)


def _is_english_control(text: str) -> bool:
    raw = text.lower()
    if re.search(r"\bhello\b", raw) or re.search(r"\bhi\b", raw):
        return True
    t = _norm(text)
    strict = [
        "english",
        "speakenglish",
        "pleasespeakenglish",
        "switchtoenglish",
        "useenglish",
    ]
    for k in strict:
        if t == k:
            return True
        if t.startswith(k) and len(t) - len(k) <= 8:
            return True
        if t.endswith(k) and len(t) - len(k) <= 8:
            return True
    return False


def _answer(text: str, session_lang: str) -> str:
    if session_lang == "zh":
        if _has_keyword(text, ["前面", "前方", "有什么", "有啥", "前面有什么", "前方有什么"]):
            return "我听到你的问题了。简化模式已跑通，下一步我们接回视觉检测。"
        if _has_keyword(text, ["在哪", "哪里", "方位", "方向", "几点钟"]):
            return "我听到你在问位置。简化模式暂未接入视觉定位。"
        if _has_keyword(text, ["多远", "距离", "多少米"]):
            return "我听到你在问距离。简化模式暂未接入视觉测距。"
        return "我在，请再说一遍你的问题。"
    else:
        if _has_keyword(text, ["what is in front", "what do you see", "what is there", "in front"]):
            return "I heard your question. Minimal mode works. Next step is reconnecting vision detection."
        if _has_keyword(text, ["where", "position", "direction"]):
            return "I heard your location question. Minimal mode has no vision localization yet."
        if _has_keyword(text, ["how far", "distance"]):
            return "I heard your distance question. Minimal mode has no vision distance yet."
        return "I'm here, please repeat your question."


def main() -> None:
    args = parse_args()

    import sounddevice as sd  # type: ignore
    import vosk  # type: ignore

    speaker = SimpleSpeaker()
    wake_words = [w.strip() for w in args.wake_word.split(",") if w.strip()]

    model_zh = vosk.Model(args.vosk_model)
    rec_zh = vosk.KaldiRecognizer(model_zh, 16000)
    rec_en = None
    if args.vosk_model_en:
        try:
            rec_en = vosk.KaldiRecognizer(vosk.Model(args.vosk_model_en), 16000)
        except Exception:
            rec_en = None

    vosk.SetLogLevel(-1)

    audio_q: "queue.Queue[bytes]" = queue.Queue()
    stop_event = threading.Event()

    def _cb(indata, _frames, _time, _status):
        audio_q.put(bytes(indata))

    stream = sd.RawInputStream(
        samplerate=16000,
        blocksize=800,
        dtype="int16",
        channels=1,
        callback=_cb,
        device=None if args.mic_device < 0 else args.mic_device,
    )
    stream.start()

    print("[SimpleVoice] Started. Say wake word.")
    stage = "await_wake"
    session_lang = ""
    wake_until = 0.0
    suppress_asr_until = 0.0
    last_key = ""
    last_ts = 0.0
    last_lang_switch_ts = 0.0

    def speak_and_gate(text: str, lang: str) -> None:
        nonlocal suppress_asr_until
        try:
            import winsound

            # Audible cue before TTS to confirm trigger.
            winsound.Beep(1200, 80)
        except Exception:
            pass
        ok = speaker.speak(text, lang)
        if not ok:
            try:
                import winsound

                # Triple-beep fallback for blind debugging if TTS fails.
                for _ in range(3):
                    winsound.Beep(700, 120)
                    time.sleep(0.05)
            except Exception:
                pass
        # Drop queued audio collected during TTS playback to avoid self-echo replay.
        while True:
            try:
                audio_q.get_nowait()
            except queue.Empty:
                break
        # Suppress self-echo after TTS playback.
        suppress_asr_until = time.time() + min(3.6, max(1.2, 0.1 * len(text)))

    # Startup audio self-check: if you cannot hear this,
    # ASR model updates will not solve the issue.
    speak_and_gate("语音自检。若听到这句话，播报链路正常。", "zh")

    try:
        while not stop_event.is_set():
            try:
                data = audio_q.get(timeout=0.1)
            except queue.Empty:
                continue

            events: list[AsrEvent] = []
            if rec_zh.AcceptWaveform(data):
                t = json.loads(rec_zh.Result()).get("text", "").strip()
                if t:
                    # If currently in English session, only keep zh results that
                    # look like an explicit language-switch request.
                    if session_lang == "en" and stage == "ready" and _lang_choice(t) != "zh":
                        pass
                    else:
                        events.append(AsrEvent(text=t, lang_hint="zh"))
            if rec_en is not None and rec_en.AcceptWaveform(data):
                t = json.loads(rec_en.Result()).get("text", "").strip()
                if t:
                    # If currently in Chinese session, only keep en results that
                    # explicitly request switching to English.
                    if session_lang == "zh" and stage == "ready" and _lang_choice(t) != "en":
                        continue
                    # In wake/language stages, ignore most random English hypotheses.
                    # Keep only likely control phrases to reduce false triggers.
                    if stage in {"await_wake", "await_lang"} and not _is_english_control(t):
                        pass
                    else:
                        events.append(AsrEvent(text=t, lang_hint="en"))

            for ev in events:
                now = time.time()
                if now < suppress_asr_until:
                    continue
                key = f"{_norm(ev.text)}|{ev.lang_hint}"
                if key == last_key and now - last_ts < 1.0:
                    continue
                last_key, last_ts = key, now
                print(f"[VoiceQ] {ev.text}")

                txt = ev.text
                compact = _norm(txt)
                if any(k in compact for k in ["退出", "结束", "quit", "exit"]):
                    speak_and_gate("好的，已退出。", "zh")
                    stop_event.set()
                    break

                control_handled = False
                if _is_wake_for_session(txt, wake_words, session_lang):
                    stage = "await_lang" if not session_lang else "ready"
                    if session_lang:
                        prompt = "我在，请提问。" if session_lang == "zh" else "I'm here. Please ask."
                        speak_and_gate(prompt, session_lang)
                    else:
                        speak_and_gate("我在。请你说：请说普通话，或者请说英文。", "zh")
                    wake_until = time.time() + 20.0
                    control_handled = True

                # Allow direct language pick even if wake word was missed.
                # This makes recovery easier in noisy environments.
                lc_any = _lang_choice(txt)
                if (not control_handled) and lc_any and stage == "await_wake":
                    session_lang = lc_any
                    stage = "ready"
                    last_lang_switch_ts = now
                    if lc_any == "zh":
                        speak_and_gate("好的，普通话。请提问。", "zh")
                    else:
                        speak_and_gate("Okay, English. Please ask.", "en")
                    wake_until = time.time() + 20.0
                    control_handled = True

                if (not control_handled) and (stage in {"await_lang", "ready"} or time.time() <= wake_until):
                    lc = _lang_choice(txt)
                    if lc:
                        # In active conversation, cross-language switch must be explicit
                        # to avoid false flips from noisy ASR (e.g. random "chinese").
                        if stage == "ready" and session_lang and lc != session_lang:
                            if not _is_explicit_lang_switch(txt, lc):
                                continue
                            # Debounce fast back-and-forth flips from dual recognizers.
                            if now - last_lang_switch_ts < 1.2:
                                continue
                        session_lang = lc
                        stage = "ready"
                        last_lang_switch_ts = now
                        if lc == "zh":
                            speak_and_gate("好的，普通话。请提问。", "zh")
                        else:
                            speak_and_gate("Okay, English. Please ask.", "en")
                        wake_until = time.time() + 20.0
                        control_handled = True

                # Important: after one control action, drop remaining events
                # in this frame to avoid immediate cross-flips.
                if control_handled:
                    break

                # Before language selection, do not treat random noise as questions.
                # This keeps the flow deterministic for: wake -> choose language -> ask question.
                if stage == "await_lang":
                    continue

                if stage == "ready" or (session_lang and time.time() <= wake_until):
                    lang = session_lang or ev.lang_hint
                    reply = _answer(txt, "zh" if lang == "zh" else "en")
                    speak_and_gate(reply, "zh" if lang == "zh" else "en")
                    wake_until = time.time() + 8.0
    finally:
        try:
            stream.stop()
            stream.close()
        except Exception:
            pass


if __name__ == "__main__":
    main()

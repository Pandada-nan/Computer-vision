"""Reusable voice interaction engine for app.py.

Packages the EXACT logic from simple_voice_loop.py into a background-thread
class.  app.py communicates through two queues (questions out, answers in),
so all ASR / TTS / state-machine code lives in ONE place – no more
"alignment" issues.
"""
from __future__ import annotations

import json
import queue
import re
import threading
import time
from dataclasses import dataclass
from typing import Optional


# ---------------------------------------------------------------------------
# Text helpers – verbatim from simple_voice_loop.py
# ---------------------------------------------------------------------------

def _norm(text: str) -> str:
    return re.sub(r"[^\w\u4e00-\u9fff]+", "", text.lower())


def _has_keyword(text: str, keywords: list[str]) -> bool:
    t = _norm(text)
    if not t:
        return False
    return any(_norm(k) in t for k in keywords if k)


def _is_explicit_lang_switch(text: str, target: str) -> bool:
    t = _norm(text)
    if target == "zh":
        strict = [
            "请说普通话", "请你说普通话", "我说普通话", "我要说普通话",
            "说普通话", "用普通话", "请说汉语", "请你说汉语",
            "speakchinese", "pleasespeakchinese", "switchtochinese",
            "usechinese", "speakmandarin",
        ]
    else:
        strict = [
            "请说英文", "请你说英文", "我说英文", "我要说英文",
            "说英文", "用英文",
            "speakenglish", "pleasespeakenglish", "switchtoenglish",
            "useenglish",
        ]
    for k in strict:
        if t == k:
            return True
        if t.startswith(k) and len(t) - len(k) <= 8:
            return True
        if t.endswith(k) and len(t) - len(k) <= 8:
            return True
        if k in t and len(t) <= len(k) + 30:
            return True
    return False


def _lang_choice(text: str) -> str:
    zh_alias = [
        "汉语", "普通话", "国语", "普通", "普话", "普通化", "普同话", "普通花",
        "请说普通话", "请你说普通话", "我说普通话", "我要说普通话",
        "zhongwen", "chinese", "speak chinese", "please speak chinese",
        "switch to chinese", "switch chinese", "use chinese",
        "chines", "chine", "mandarin", "mandrin", "cn",
    ]
    en_alias = [
        "英文", "英语", "请说英文", "请你说英文", "我说英文", "我要说英文",
        "english", "en", "英",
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
    if _has_keyword(text, ["小助理", "小助手", "小住理", "小助力"]):
        return True
    if "小" in t and any(m in t for m in ["助", "手", "住", "主", "术"]) and any(
        e in t for e in ["理", "里", "力", "立"]
    ):
        return True
    for w in wake_words:
        nw = _norm(w)
        if not nw:
            continue
        if re.search(r"[a-z]", w.lower()):
            if re.search(rf"\b{re.escape(w.lower())}\b", raw):
                return True
        elif nw in t:
            return True
    return False


def _is_wake_for_session(text: str, wake_words: list[str], session_lang: str) -> bool:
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
        if "小" in t and any(m in t for m in ["助", "手", "住", "主", "术"]) and any(
            e in t for e in ["理", "里", "力", "立"]
        ):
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
        "english", "speakenglish", "pleasespeakenglish",
        "switchtoenglish", "useenglish",
    ]
    for k in strict:
        if t == k:
            return True
        if t.startswith(k) and len(t) - len(k) <= 8:
            return True
        if t.endswith(k) and len(t) - len(k) <= 8:
            return True
    return False


# ---------------------------------------------------------------------------
# TTS – verbatim from simple_voice_loop.py SimpleSpeaker
# ---------------------------------------------------------------------------

class _Speaker:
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


# ---------------------------------------------------------------------------
# Internal ASR event
# ---------------------------------------------------------------------------

@dataclass
class _AsrEvent:
    text: str
    lang_hint: str


# ---------------------------------------------------------------------------
# Public engine class
# ---------------------------------------------------------------------------

class VoiceInteractionEngine:
    """Drop-in voice interaction engine for app.py.

    Runs the SAME state machine as simple_voice_loop.py in a background
    thread.  Communicates with app.py through queues:

      pop_question()  -> user questions needing vision-based answers
      send_answer()   <- answers from app.py to be spoken aloud
      pop_command()   -> control commands (pause / resume / quit)
    """

    def __init__(
        self,
        vosk_model_path: str,
        vosk_model_en_path: str = "",
        mic_device: int = -1,
        wake_word: str = "小助理,hello",
    ) -> None:
        self.enabled = True
        self._speaker = _Speaker()
        self._wake_words = [w.strip() for w in wake_word.split(",") if w.strip()]
        self._question_q: "queue.Queue[tuple[str, str]]" = queue.Queue()
        self._answer_q: "queue.Queue[tuple[str, str]]" = queue.Queue()
        self._command_q: "queue.Queue[tuple[str, str]]" = queue.Queue()
        self._stop_event = threading.Event()
        self.session_lang: str = ""
        self.stage: str = "await_wake"
        self.quit_requested: bool = False
        self.last_spoken: str = ""

        try:
            import sounddevice as sd  # type: ignore
            import vosk  # type: ignore
        except ImportError as exc:
            print(f"[VoiceEngine] Missing dependency: {exc}")
            self.enabled = False
            return

        try:
            model_zh = vosk.Model(vosk_model_path)
            self._rec_zh = vosk.KaldiRecognizer(model_zh, 16000)
        except Exception as exc:
            print(f"[VoiceEngine] Failed to load Vosk model: {exc}")
            self.enabled = False
            return

        self._rec_en = None
        if vosk_model_en_path:
            try:
                self._rec_en = vosk.KaldiRecognizer(vosk.Model(vosk_model_en_path), 16000)
            except Exception:
                self._rec_en = None

        vosk.SetLogLevel(-1)

        self._audio_q: "queue.Queue[bytes]" = queue.Queue()

        def _cb(indata, _frames, _time, _status):
            self._audio_q.put(bytes(indata))

        try:
            self._stream = sd.RawInputStream(
                samplerate=16000,
                blocksize=800,
                dtype="int16",
                channels=1,
                callback=_cb,
                device=None if mic_device < 0 else mic_device,
            )
            self._stream.start()
        except Exception as exc:
            print(f"[VoiceEngine] Cannot open mic: {exc}")
            self.enabled = False
            return

        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()
        print("[VoiceEngine] Started. Say wake word.")

    # -- public API ---------------------------------------------------------

    def pop_question(self) -> Optional[tuple[str, str]]:
        """Return (question_text, session_lang) or None."""
        try:
            return self._question_q.get_nowait()
        except queue.Empty:
            return None

    def send_answer(self, text: str, lang: str) -> None:
        """Queue a vision-based answer for TTS playback."""
        self._answer_q.put((text, lang))

    def pop_command(self) -> Optional[tuple[str, str]]:
        """Return (command, value) or None.  Commands: pause, resume, quit."""
        try:
            return self._command_q.get_nowait()
        except queue.Empty:
            return None

    def close(self) -> None:
        self._stop_event.set()
        if not self.enabled:
            return
        try:
            self._stream.stop()
            self._stream.close()
        except Exception:
            pass

    # -- internal -----------------------------------------------------------

    def _speak_and_gate(self, text: str, lang: str) -> None:
        self.last_spoken = text
        try:
            import winsound
            winsound.Beep(1200, 80)
        except Exception:
            pass
        ok = self._speaker.speak(text, lang)
        if not ok:
            try:
                import winsound
                for _ in range(3):
                    winsound.Beep(700, 120)
                    time.sleep(0.05)
            except Exception:
                pass
        while True:
            try:
                self._audio_q.get_nowait()
            except queue.Empty:
                break
        self._suppress_until = time.time() + min(3.6, max(1.2, 0.1 * len(text)))

    # -----------------------------------------------------------------------
    # Worker – mirrors simple_voice_loop.py main() line-for-line.
    # Only change: _answer() replaced by question queue + answer queue.
    # -----------------------------------------------------------------------

    def _worker(self) -> None:  # noqa: C901
        self._suppress_until = 0.0
        last_key = ""
        last_ts = 0.0
        last_lang_switch_ts = 0.0
        wake_until = 0.0

        self._speak_and_gate("语音自检。若听到这句话，播报链路正常。", "zh")

        while not self._stop_event.is_set():
            # Deliver queued answers from app.py
            try:
                ans_text, ans_lang = self._answer_q.get_nowait()
                if ans_text:
                    self._speak_and_gate(ans_text, ans_lang)
                    wake_until = time.time() + 8.0
            except queue.Empty:
                pass

            try:
                data = self._audio_q.get(timeout=0.1)
            except queue.Empty:
                continue

            events: list[_AsrEvent] = []
            if self._rec_zh.AcceptWaveform(data):
                t = json.loads(self._rec_zh.Result()).get("text", "").strip()
                if t:
                    if self.session_lang == "en" and self.stage == "ready" and _lang_choice(t) != "zh":
                        pass
                    else:
                        events.append(_AsrEvent(text=t, lang_hint="zh"))
            if self._rec_en is not None and self._rec_en.AcceptWaveform(data):
                t = json.loads(self._rec_en.Result()).get("text", "").strip()
                if t:
                    if self.session_lang == "zh" and self.stage == "ready" and _lang_choice(t) != "en":
                        continue
                    if self.stage in {"await_wake", "await_lang"} and not _is_english_control(t):
                        pass
                    else:
                        events.append(_AsrEvent(text=t, lang_hint="en"))

            for ev in events:
                now = time.time()
                if now < self._suppress_until:
                    continue
                key = f"{_norm(ev.text)}|{ev.lang_hint}"
                if key == last_key and now - last_ts < 1.0:
                    continue
                last_key, last_ts = key, now
                print(f"[VoiceQ] {ev.text}")

                txt = ev.text
                compact = _norm(txt)
                if any(k in compact for k in ["退出", "结束", "quit", "exit"]):
                    self._speak_and_gate("好的，已退出。", "zh")
                    self.quit_requested = True
                    self._command_q.put(("quit", ""))
                    self._stop_event.set()
                    break

                if any(k in compact for k in ["暂停", "先停", "pause"]):
                    lang = self.session_lang or "zh"
                    self._speak_and_gate("已暂停。" if lang == "zh" else "Paused.", lang)
                    self._command_q.put(("pause", ""))
                    continue
                if any(k in compact for k in ["继续", "恢复", "resume", "continue", "开始引导"]):
                    lang = self.session_lang or "zh"
                    self._speak_and_gate("已恢复。" if lang == "zh" else "Resumed.", lang)
                    self._command_q.put(("resume", ""))
                    continue

                control_handled = False
                if _is_wake_for_session(txt, self._wake_words, self.session_lang):
                    self.stage = "await_lang" if not self.session_lang else "ready"
                    if self.session_lang:
                        prompt = "我在，请提问。" if self.session_lang == "zh" else "I'm here. Please ask."
                        self._speak_and_gate(prompt, self.session_lang)
                    else:
                        self._speak_and_gate("我在。请你说：请说普通话，或者请说英文。", "zh")
                    wake_until = time.time() + 20.0
                    control_handled = True

                lc_any = _lang_choice(txt)
                if (not control_handled) and lc_any and self.stage == "await_wake":
                    self.session_lang = lc_any
                    self.stage = "ready"
                    last_lang_switch_ts = now
                    if lc_any == "zh":
                        self._speak_and_gate("好的，普通话。请提问。", "zh")
                    else:
                        self._speak_and_gate("Okay, English. Please ask.", "en")
                    wake_until = time.time() + 20.0
                    control_handled = True

                if (not control_handled) and (self.stage in {"await_lang", "ready"} or time.time() <= wake_until):
                    lc = _lang_choice(txt)
                    if lc:
                        if self.stage == "ready" and self.session_lang and lc != self.session_lang:
                            if not _is_explicit_lang_switch(txt, lc):
                                continue
                            if now - last_lang_switch_ts < 1.2:
                                continue
                        self.session_lang = lc
                        self.stage = "ready"
                        last_lang_switch_ts = now
                        if lc == "zh":
                            self._speak_and_gate("好的，普通话。请提问。", "zh")
                        else:
                            self._speak_and_gate("Okay, English. Please ask.", "en")
                        wake_until = time.time() + 20.0
                        control_handled = True

                if control_handled:
                    break

                if self.stage == "await_lang":
                    continue

                if self.stage == "ready" or (self.session_lang and time.time() <= wake_until):
                    lang = self.session_lang or ev.lang_hint
                    self._question_q.put((txt, "zh" if lang == "zh" else "en"))
                    wake_until = time.time() + 8.0

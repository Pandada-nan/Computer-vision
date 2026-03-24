from __future__ import annotations

import json
import queue
import re
import threading
import time
from dataclasses import dataclass
from typing import Optional


@dataclass
class VoiceAction:
    action: str
    value: str = ""
    raw_text: str = ""
    lang_hint: str = ""


class VoiceCommandListener:
    """
    Continuous local voice command listener based on Vosk + sounddevice.
    """

    def __init__(
        self,
        enabled: bool = False,
        model_path: str = "",
        model_path_en: str = "",
        sample_rate: int = 16000,
        mic_device: Optional[int] = None,
        language: str = "zh",
        wake_word: str = "",
        question_only: bool = True,
        use_partial_asr: bool = False,
        classroom_mode: bool = False,
        wake_window_s: float = 4.0,
        fixed_phrase_mode: bool = False,
        audio_blocksize: int = 800,
        partial_emit_interval_s: float = 0.1,
        dedupe_interval_s: float = 0.2,
    ) -> None:
        self.enabled = enabled
        self.model_path = model_path.strip()
        self.model_path_en = model_path_en.strip()
        self.sample_rate = sample_rate
        self.mic_device = mic_device
        self.language = language
        self.wake_words = [w.strip().lower() for w in wake_word.split(",") if w.strip()]
        self.question_only = question_only
        self.use_partial_asr = use_partial_asr
        self.classroom_mode = classroom_mode
        self.wake_window_s = wake_window_s
        self.fixed_phrase_mode = fixed_phrase_mode
        self.audio_blocksize = max(800, int(audio_blocksize))
        self.partial_emit_interval_s = max(0.08, float(partial_emit_interval_s))
        self.dedupe_interval_s = max(0.12, float(dedupe_interval_s))
        self._wake_active_until = 0.0
        self._input_enabled = True
        self._was_enabled = True
        self._session_lang = ""
        self._session_ready = False
        self._locked_buffer: list[VoiceAction] = []
        self._last_emit_key = ""
        self._last_emit_ts = 0.0
        self._stop_event = threading.Event()
        self._audio_q: "queue.Queue[bytes]" = queue.Queue()
        self._actions: "queue.Queue[VoiceAction]" = queue.Queue()
        self._thread: Optional[threading.Thread] = None
        self._stream = None

        if not enabled:
            return
        if not self.model_path:
            print("[Voice] --voice-control enabled but --vosk-model is empty. Voice control disabled.")
            self.enabled = False
            return

        try:
            import sounddevice as sd  # type: ignore
            import vosk  # type: ignore
        except ImportError:
            print("[Voice] Missing dependencies. Install: pip install vosk sounddevice")
            self.enabled = False
            return

        try:
            self._model = vosk.Model(self.model_path)
            self._recognizer_main = vosk.KaldiRecognizer(self._model, self.sample_rate)
            self._recognizer_en = None
            if self.model_path_en:
                try:
                    self._model_en = vosk.Model(self.model_path_en)
                    self._recognizer_en = vosk.KaldiRecognizer(self._model_en, self.sample_rate)
                except Exception as exc:
                    print(f"[Voice] Failed to load secondary EN model: {exc}")
            vosk.SetLogLevel(-1)
        except Exception as exc:
            print(f"[Voice] Failed to load Vosk model: {exc}")
            self.enabled = False
            return

        def _audio_callback(indata, _frames, _time, _status):
            self._audio_q.put(bytes(indata))

        try:
            self._stream = sd.RawInputStream(
                samplerate=self.sample_rate,
                blocksize=self.audio_blocksize,
                dtype="int16",
                channels=1,
                callback=_audio_callback,
                device=self.mic_device,
            )
            self._stream.start()
        except Exception as exc:
            print(f"[Voice] Cannot open microphone stream: {exc}")
            self.enabled = False
            return

        self._thread = threading.Thread(target=self._worker, daemon=True)
        self._thread.start()
        print("[Voice] Continuous voice command listening started.")

    def _worker(self) -> None:
        last_partial_main = ""
        last_partial_en = ""
        last_partial_emit = 0.0
        while not self._stop_event.is_set():
            try:
                data = self._audio_q.get(timeout=0.03)
            except queue.Empty:
                continue

            is_enabled = self._input_enabled

            if is_enabled and not self._was_enabled and self._locked_buffer:
                buf = self._locked_buffer[:]
                self._locked_buffer.clear()
                for a in buf:
                    self._emit_action(a)
            self._was_enabled = is_enabled

            act_main, last_partial_main, last_partial_emit = self._consume_recognizer(
                self._recognizer_main, data, last_partial_main, last_partial_emit
            )
            if act_main is not None:
                if self._session_lang == "en" and self._session_ready:
                    if not self._text_has_zh_lang_choice(act_main.raw_text):
                        act_main = None
                if act_main is not None:
                    if is_enabled:
                        self._emit_action(act_main)
                    else:
                        self._locked_buffer.append(act_main)

            if self._recognizer_en is not None:
                act_en, last_partial_en, last_partial_emit = self._consume_recognizer(
                    self._recognizer_en, data, last_partial_en, last_partial_emit
                )
                if act_en is not None:
                    if self._session_lang == "zh" and self._session_ready:
                        if not self._text_has_en_lang_choice(act_en.raw_text):
                            act_en = None
                    elif not self._session_ready:
                        if not self._text_is_english_control(act_en.raw_text):
                            act_en = None
                    if act_en is not None:
                        if is_enabled:
                            self._emit_action(act_en)
                        else:
                            self._locked_buffer.append(act_en)

    def _consume_recognizer(self, recognizer, data: bytes, last_partial: str, last_partial_emit: float):
        if recognizer.AcceptWaveform(data):
            try:
                text = json.loads(recognizer.Result()).get("text", "").strip().lower()
            except Exception:
                text = ""
            text = self._preprocess_text(text)
            if not text:
                return None, "", last_partial_emit
            action = self._parse_text_to_action(text)
            return action, "", last_partial_emit

        if self.use_partial_asr and self._input_enabled:
            try:
                ptext = json.loads(recognizer.PartialResult()).get("partial", "").strip().lower()
            except Exception:
                ptext = ""
            ptext = self._preprocess_text(ptext)
            if len(ptext) >= 1 and ptext != last_partial:
                now = time.time()
                if now - last_partial_emit > self.partial_emit_interval_s:
                    action = self._parse_text_to_action(ptext)
                    if action is not None:
                        return action, ptext, now
        return None, last_partial, last_partial_emit

    def _emit_action(self, action: VoiceAction) -> None:
        raw_norm = re.sub(r"[^\w\u4e00-\u9fff]+", "", action.raw_text.lower())[:64]
        key = f"{action.action}|{action.value}|{raw_norm}"
        now = time.time()
        dedupe_window = self.dedupe_interval_s
        if action.action == "utterance":
            dedupe_window = max(dedupe_window, 0.4)
        elif action.action == "set_lang":
            # Prevent "普通话/英文" partial-ASR bursts from firing repeatedly.
            dedupe_window = max(dedupe_window, 1.2)
        if key == self._last_emit_key and now - self._last_emit_ts < dedupe_window:
            return
        self._last_emit_key = key
        self._last_emit_ts = now
        self._actions.put(action)

    def _preprocess_text(self, text: str) -> str:
        if not text:
            return ""
        t = text.strip().lower()
        if not t:
            return ""
        if self.wake_words:
            compact = t.replace(" ", "")
            hit = ""
            for wake in self.wake_words:
                wk = wake.replace(" ", "")
                if wk and wk in compact:
                    hit = wk
                    break
            now = time.time()
            if self.fixed_phrase_mode and not hit:
                # Tolerate common near-misses for wake phrase at the first turn.
                if any(k in compact for k in ["小助理", "小助里", "小主力", "小朱丽", "xiaozhuli"]):
                    hit = "小助理"
                elif compact in {"你好", "您好", "嗨", "hello", "hi"}:
                    # Allow greeting-only as first-turn wake in fixed phrase mode.
                    self._wake_active_until = now + 25.0
                    return compact
            if self.classroom_mode:
                if hit:
                    self._wake_active_until = now + self.wake_window_s
                    compact = compact.replace(hit, "", 1).strip()
                    return compact if compact else hit
                if now <= self._wake_active_until:
                    # Classroom mode also keeps session alive while user is speaking,
                    # so follow-up turns do not need repeating wake word.
                    if compact:
                        self._wake_active_until = now + self.wake_window_s
                    return compact.strip()
                return ""

            # Non-classroom mode: one wake opens a conversation window.
            # This lets users continue with follow-ups (e.g., "普通话", "我前面有什么")
            # without repeating the wake word each sentence.
            session_open_s = 25.0
            session_keepalive_s = 8.0
            if hit:
                self._wake_active_until = now + session_open_s
                compact = compact.replace(hit, "", 1).strip()
                return compact if compact else hit
            if now <= self._wake_active_until:
                if compact:
                    self._wake_active_until = now + session_keepalive_s
                return compact.strip()
            return ""
        return t

    def _infer_lang(self, text: str) -> str:
        if re.search(r"[a-zA-Z]", text):
            return "en"
        return "zh"

    def _parse_text_to_action(self, text: str) -> Optional[VoiceAction]:
        if self.fixed_phrase_mode:
            return self._parse_fixed_phrase_action(text)

        compact = text.replace(" ", "")
        if any(
            k in compact
            for k in [
                "汉语",
                "普通话",
                "国语",
                "普通",
                "普话",
                "chinese",
                "speakchinese",
                "pleasespeakchinese",
                "switchtochinese",
                "switchchinese",
                "usechinese",
                "chines",
                "chine",
                "mandarin",
                "mandrin",
            ]
        ):
            if self.question_only:
                return VoiceAction(action="utterance", raw_text=text, lang_hint="zh")
            return VoiceAction(action="set_lang", value="zh", raw_text=text, lang_hint="zh")
        if any(k in compact for k in ["英文", "英语", "english"]):
            if self.question_only:
                return VoiceAction(action="utterance", raw_text=text, lang_hint="en")
            return VoiceAction(action="set_lang", value="en", raw_text=text, lang_hint="en")
        if any(k in compact for k in ["退出", "结束", "关闭系统", "停止系统", "quit", "exit"]):
            return VoiceAction(action="quit", raw_text=text, lang_hint=self._infer_lang(text))
        if any(k in compact for k in ["暂停", "先停", "stopguide", "pause"]):
            return VoiceAction(action="pause", raw_text=text, lang_hint=self._infer_lang(text))
        if any(k in compact for k in ["继续", "恢复", "resume", "continue", "开始引导"]):
            return VoiceAction(action="resume", raw_text=text, lang_hint=self._infer_lang(text))

        # Examples:
        # 目标是labubu / 切换到杯子 / 换成手机 / 找杯子
        patterns = [
            r"(?:目标是|目标为|切换到|换成|换为|找|寻找|查找)([\u4e00-\u9fffA-Za-z0-9_\-]+)",
            r"(?:target|object)\s*(?:is|to)?\s*([A-Za-z0-9_\- ]+)",
            r"(?:find|locate|track)\s*([A-Za-z0-9_\- ]+)",
            r"(?:switchto|switch|change to|changeto)\s*([A-Za-z0-9_\- ]+)",
        ]
        for p in patterns:
            m = re.search(p, compact)
            if m:
                label = m.group(1).strip()
                if label:
                    return VoiceAction(
                        action="set_target",
                        value=label,
                        raw_text=text,
                        lang_hint=self._infer_lang(text),
                    )
        if self.question_only and not self._looks_like_question(compact):
            return None
        return VoiceAction(action="utterance", raw_text=text, lang_hint=self._infer_lang(text))

    def _parse_fixed_phrase_action(self, text: str) -> Optional[VoiceAction]:
        compact = re.sub(r"[^\w\u4e00-\u9fff]", "", text.lower())

        # Fixed control commands.
        quit_phrases = {"退出", "结束", "关闭系统", "quitsystem", "quit", "exit"}
        pause_phrases = {"暂停", "先停", "pause", "stopguide"}
        resume_phrases = {"继续", "恢复", "resume", "continue"}
        greeting_phrases = {
            "你好小达",
            "你好小助理",
            "小助理",
            "hello dada",
            "hellodada",
            "你好",
            "hello",
        }
        zh_pick = {
            "汉语",
            "普通话",
            "国语",
            "普通",
            "普话",
            "说普通话",
            "用普通话",
            "请说普通话",
            "请你说普通话",
            "我说普通话",
            "我要说普通话",
            "zhongwen",
            "chinese",
            "speakchinese",
            "pleasespeakchinese",
            "switchtochinese",
            "switchchinese",
            "usechinese",
            "chines",
            "chine",
            "mandarin",
            "mandrin",
        }
        en_pick = {
            "英文",
            "英语",
            "说英文",
            "用英文",
            "请说英文",
            "请你说英文",
            "我说英文",
            "我要说英文",
            "english",
            "yingwen",
        }

        if compact in quit_phrases:
            return VoiceAction(action="quit", raw_text=text, lang_hint=self._infer_lang(text))
        if compact in pause_phrases:
            return VoiceAction(action="pause", raw_text=text, lang_hint=self._infer_lang(text))
        if compact in resume_phrases:
            return VoiceAction(action="resume", raw_text=text, lang_hint=self._infer_lang(text))
        if compact in zh_pick:
            if self.question_only:
                return VoiceAction(action="utterance", raw_text=text, lang_hint="zh")
            return VoiceAction(action="set_lang", value="zh", raw_text=text, lang_hint="zh")
        if compact in en_pick:
            if self.question_only:
                return VoiceAction(action="utterance", raw_text=text, lang_hint="en")
            return VoiceAction(action="set_lang", value="en", raw_text=text, lang_hint="en")
        if compact in greeting_phrases:
            return VoiceAction(action="utterance", raw_text=text, lang_hint=self._infer_lang(text))

        # Fixed scene queries.
        fixed_queries = {
            "我前面有什么",
            "前面有什么",
            "我前方有什么",
            "前方有什么",
            "whatisinfrontofme",
            "whatisinfront",
            "whatdoyousee",
            "whereislabubu",
            "拉布布在哪里",
            "labubu在哪里",
            "whereiscoke",
            "可乐在哪里",
            "雪碧在哪里",
            "sprite在哪里",
            "howfarislabubu",
            "labubu离我多远",
            "拉布布离我多远",
            "howfariscoke",
            "可乐离我多远",
        }
        if compact in fixed_queries:
            return VoiceAction(action="utterance", raw_text=text, lang_hint=self._infer_lang(text))

        # Fuzzy intent matching for common ASR near-misses in fixed mode.
        if (
            any(k in compact for k in ["前面", "前方"])
            and any(k in compact for k in ["什么", "有啥", "啥", "哪些", "有"])
        ):
            return VoiceAction(action="utterance", raw_text=text, lang_hint=self._infer_lang(text))
        if (
            ("whatis" in compact or "what" in compact)
            and any(k in compact for k in ["infront", "front", "there", "see"])
        ):
            return VoiceAction(action="utterance", raw_text=text, lang_hint=self._infer_lang(text))

        # In fixed mode, ignore non-predefined sentences.
        return None

    def _looks_like_question(self, compact: str) -> bool:
        keywords = [
            "什么",
            "有啥",
            "哪里",
            "在哪",
            "方位",
            "方向",
            "几点",
            "多远",
            "距离",
            "多少米",
            "howfar",
            "where",
            "what",
            "distance",
        ]
        conversation_words = [
            "你好",
            "您好",
            "嗨",
            "hello",
            "hi",
            "小达",
            "小助理",
            "dada",
            "普通话",
            "汉语",
            "英文",
            "chinese",
            "english",
        ]
        object_words = [
            "labubu",
            "可乐",
            "雪碧",
            "芬达",
            "瓶",
            "罐",
            "杯",
            "手机",
            "coke",
            "sprite",
            "fanta",
            "bottle",
            "can",
            "cup",
            "phone",
        ]
        return (
            any(k in compact for k in keywords)
            or any(k in compact for k in object_words)
            or any(k in compact for k in conversation_words)
        )

    def set_input_enabled(self, enabled: bool) -> None:
        self._input_enabled = enabled

    def set_session_info(self, lang: str, ready: bool) -> None:
        self._session_lang = lang
        self._session_ready = ready

    @staticmethod
    def _text_has_zh_lang_choice(text: str) -> bool:
        t = re.sub(r"[^\w\u4e00-\u9fff]+", "", text.lower())
        return any(k in t for k in [
            "汉语", "普通话", "国语", "普通", "普话", "普通化", "普同话", "普通花",
            "chinese", "mandarin", "cn", "zhongwen",
            "speakchinese", "pleasespeakchinese", "switchtochinese", "usechinese",
        ])

    @staticmethod
    def _text_has_en_lang_choice(text: str) -> bool:
        t = re.sub(r"[^\w\u4e00-\u9fff]+", "", text.lower())
        return any(k in t for k in [
            "英文", "英语", "英",
            "english", "en",
            "speakenglish", "pleasespeakenglish", "switchtoenglish", "useenglish",
        ])

    @staticmethod
    def _text_is_english_control(text: str) -> bool:
        raw = text.lower()
        if re.search(r"\bhello\b", raw) or re.search(r"\bhi\b", raw):
            return True
        t = raw.replace(" ", "")
        for k in ["english", "speakenglish", "pleasespeakenglish", "switchtoenglish", "useenglish"]:
            if t == k:
                return True
            if t.startswith(k) and len(t) - len(k) <= 8:
                return True
            if t.endswith(k) and len(t) - len(k) <= 8:
                return True
        return False

    def drain_actions(self) -> None:
        while True:
            try:
                self._actions.get_nowait()
            except queue.Empty:
                break
        self._locked_buffer.clear()

    def pop_action(self) -> Optional[VoiceAction]:
        if not self.enabled:
            return None
        try:
            return self._actions.get_nowait()
        except queue.Empty:
            return None

    def close(self) -> None:
        if not self.enabled:
            return
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:
                pass

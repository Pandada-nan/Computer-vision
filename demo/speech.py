from __future__ import annotations

import queue
import re
import threading
import time
from typing import Optional


class SpeechEngine:
    def __init__(self, enabled: bool = True, cooldown_s: float = 1.0, language: str = "en") -> None:
        self.enabled = enabled
        self.cooldown_s = cooldown_s
        self.language = language.lower()
        self._last_text = ""
        self._last_time = 0.0
        self._queue: "queue.Queue[tuple[str, str]]" = queue.Queue()
        self._stop_event = threading.Event()
        self._engine = None
        self._worker: Optional[threading.Thread] = None
        self._engine_lock = threading.Lock()
        self._voice_id_zh: Optional[str] = None
        self._voice_id_en: Optional[str] = None
        self._sync_mode = True

        if not enabled:
            return

        try:
            import pyttsx3  # type: ignore
        except ImportError:
            print("[Speech] pyttsx3 not installed, speech is disabled.")
            self.enabled = False
            return

        try:
            engine = pyttsx3.init()
            self._discover_voices(engine)
            engine.stop()
        except Exception:
            pass
        self._engine = None
        if not self._sync_mode:
            self._worker = threading.Thread(target=self._speak_worker, daemon=True)
            self._worker.start()

    def _reinit_engine(self) -> bool:
        try:
            import pyttsx3  # type: ignore
        except Exception:
            return False
        try:
            self._engine = pyttsx3.init()
            self._discover_voices()
            self._select_voice_by_language()
            return True
        except Exception:
            return False

    def _drain_queue(self) -> None:
        # Drop stale utterances so the user hears the latest answer first.
        while True:
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break

    def _discover_voices(self, engine=None) -> None:
        e = engine if engine is not None else self._engine
        if e is None:
            return

        try:
            voices = e.getProperty("voices")
        except Exception:
            return

        if not voices:
            return

        for v in voices:
            text = f"{getattr(v, 'id', '')} {getattr(v, 'name', '')}".lower()
            langs = getattr(v, "languages", [])
            for item in langs:
                text += f" {str(item).lower()}"

            vid = getattr(v, "id", None)
            if vid and self._voice_id_zh is None and any(k in text for k in ["zh", "chinese", "mandarin"]):
                self._voice_id_zh = vid
            if vid and self._voice_id_en is None and any(k in text for k in ["en", "english"]):
                self._voice_id_en = vid

    def _set_voice(self, lang: str) -> None:
        if self._engine is None:
            return
        selected_id = self._voice_id_zh if lang.startswith("zh") else self._voice_id_en
        if selected_id:
            try:
                self._engine.setProperty("voice", selected_id)
            except Exception:
                pass

    def _select_voice_by_language(self) -> None:
        if self.language.startswith("zh"):
            self._set_voice("zh")
        elif self.language.startswith("en"):
            self._set_voice("en")

    @staticmethod
    def _infer_text_lang(text: str) -> str:
        if re.search(r"[\u4e00-\u9fff]", text):
            return "zh"
        return "en"

    def maybe_speak(self, text: str, force: bool = False) -> None:
        if not self.enabled:
            return
        if not text:
            return

        text = str(text).strip()
        if not text:
            return

        now = time.time()
        if (not force) and text == self._last_text and now - self._last_time < self.cooldown_s:
            return

        lang_hint = self._infer_text_lang(text) if self.language == "auto" else self.language

        if self._sync_mode:
            # Synchronous playback is more reliable for accessibility prompts.
            self._speak_text(text, lang_hint)
            self._last_text = text
            self._last_time = now
            return

        if force:
            self._drain_queue()
            self._speak_text(text, lang_hint)
            self._last_text = text
            self._last_time = now
            return

        self._last_text = text
        self._last_time = now
        self._queue.put((text, lang_hint))

    def _speak_text(self, text: str, lang_hint: str) -> None:
        with self._engine_lock:
            import pyttsx3  # type: ignore

            try:
                import winsound
                winsound.Beep(1200, 80)
            except Exception:
                pass

            ok = False
            for attempt in range(2):
                engine = None
                try:
                    engine = pyttsx3.init()
                    if attempt == 1:
                        self._voice_id_zh = None
                        self._voice_id_en = None
                        self._discover_voices(engine)
                    try:
                        engine.setProperty("volume", 1.0)
                    except Exception:
                        pass
                    try:
                        engine.setProperty("rate", 175)
                    except Exception:
                        pass
                    try:
                        engine.stop()
                    except Exception:
                        pass
                    selected_id = self._voice_id_zh if lang_hint.startswith("zh") else self._voice_id_en
                    if selected_id:
                        try:
                            engine.setProperty("voice", selected_id)
                        except Exception:
                            pass
                    engine.say(text)
                    engine.runAndWait()
                    ok = True
                    return
                except Exception:
                    continue
                finally:
                    if engine is not None:
                        try:
                            engine.stop()
                        except Exception:
                            pass

            if not ok:
                try:
                    import winsound
                    for _ in range(3):
                        winsound.Beep(700, 120)
                        time.sleep(0.05)
                except Exception:
                    pass
                print("[Speech] Warning: failed to speak utterance.")

    def _speak_worker(self) -> None:
        while not self._stop_event.is_set():
            try:
                text, lang_hint = self._queue.get(timeout=0.2)
            except queue.Empty:
                continue

            if self._engine is None:
                continue

            self._speak_text(text, lang_hint)

    def close(self) -> None:
        if not self.enabled:
            return
        self._stop_event.set()
        if self._worker is not None:
            self._worker.join(timeout=1.0)

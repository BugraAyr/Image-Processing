import threading
import time

class SoundAlertManager:
    """
    Kullanıcıya sesli geri bildirim sağlayan asenkron yönetici.
    Video akışının (FPS) donmaması için sesleri ayrı bir iş parçacığında (thread) oynatır
    ve ardışık konuşmaları engellemek için soğuma süresi (cooldown) uygular.
    """
    def __init__(self, cooldown_seconds=4.0, enabled=True):
        self.cooldown_seconds = cooldown_seconds
        self.enabled = enabled
        self.last_spoken_time = 0.0
        self.last_message = ""
        self.lock = threading.Lock()
        self.engine = None
        self._init_engine()

    def _init_engine(self):
        try:
            import pyttsx3
            self.engine = pyttsx3.init()
            # Konuşma hızını biraz hızlandır (varsayılan genelde 200)
            self.engine.setProperty('rate', 170)
        except Exception as e:
            print(f"[SoundAlertManager] TTS başlatılamadı ({e}), sesli uyarı devre dışı.")
            self.engine = None

    def speak(self, text):
        if not self.enabled or not self.engine:
            return

        current_time = time.time()
        # Aynı mesajı veya çok sık mesajı ardı ardına söyleme
        if current_time - self.last_spoken_time < self.cooldown_seconds:
            return

        self.last_spoken_time = current_time
        self.last_message = text

        # Ayrı bir thread üzerinde çalıştır
        threading.Thread(target=self._speak_worker, args=(text,), daemon=True).start()

    def _speak_worker(self, text):
        with self.lock:
            try:
                import pyttsx3
                # Her thread'de temiz döngü için tts nesnesi
                engine = pyttsx3.init()
                engine.setProperty('rate', 170)
                engine.say(text)
                engine.runAndWait()
            except Exception:
                pass

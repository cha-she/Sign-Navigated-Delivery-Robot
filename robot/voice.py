"""Speech commands: records from the laptop's own microphone and returns what was said. No internet needed.

Two speech programs work together, both on this laptop:
  Whisper  decides what was said. It is the accurate one, also with noise in the room. It runs as a separate program
           (robot/whisper_helper.py), is loaded once when the dashboard starts, and answers in 1 to 2 seconds.
  Vosk     is small and listens along while you speak: it notices when you have finished, so there is no fixed waiting
           time, and it hears "stop" at once while the robot drives. If Whisper cannot start, Vosk does everything.

Vosk is given only the phrases the robot understands ("room four", "follow the signs", "stop"), so it picks one of
those instead of guessing any English sentence. Anything else comes back as "[unk]" (unknown).

The Astra camera also has a microphone, and Windows may use it by default. Recording from it slows down the
camera's depth pictures, and it hardly hears anything, so it is never used: the laptop's own microphone is.
"""
import glob
import importlib.util
import json
import os
import queue
import re
import subprocess
import sys
import threading
import time

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))      # the project folder
NUMBER_WORDS = ['zero', 'one', 'two', 'three', 'four', 'five', 'six', 'seven', 'eight', 'nine', 'ten', 'eleven',
                'twelve', 'thirteen', 'fourteen', 'fifteen', 'sixteen', 'seventeen', 'eighteen', 'nineteen', 'twenty']
NEVER_USE = ('astra', 'orbbec', 'sound mapper', 'primary sound', 'stereo mix')   # not a laptop microphone
RATE = 16000                         # samples per second that both speech programs expect
MODELS = os.path.expanduser('~/.cache/huggingface/hub/models--Systran--faster-whisper-{}/snapshots/*/model.bin')
PYTHON_FILE = os.path.join(HERE, 'models', 'whisper_python.txt')        # only on this laptop: which Python has faster-whisper
COMMAND = re.compile(r'\b(stop|follow)\b|\brooms?\W+(\w+\W+)?(\d+|' + '|'.join(NUMBER_WORDS) + r')\b', re.I)


HINT_END = re.compile(r'(?<=\w)\W+follow the signs\W+stop\W*$', re.I)       # in noise Whisper may add the end of its hint


def spoken(name):
    """How a destination is said: 'room 4' -> 'room four'."""
    return re.sub(r'\d+', lambda m: NUMBER_WORDS[int(m.group())] if int(m.group()) < len(NUMBER_WORDS)
                  else m.group(), str(name).lower()).strip()


class Whisper:
    """The Whisper program: started in the background, asked one question at a time."""

    def __init__(self, settings):
        self.s = settings
        self.state = 'off'                  # off -> loading -> ready, or failed (self.why says why)
        self.why = ''
        self.process = None
        self.answers = queue.Queue()

    def python(self):
        """A Python that has faster-whisper: this one, else the one written in models/whisper_python.txt."""
        if importlib.util.find_spec('faster_whisper') is not None:
            return sys.executable
        try:
            with open(PYTHON_FILE, encoding='utf-8-sig') as file:
                path = file.read().strip()
        except (OSError, ValueError):       # no such file, or not plain text
            return None
        return path if os.path.isfile(path) else None

    def start(self):
        """Starts loading, and returns at once. Does nothing while it is loading or ready."""
        if self.state in ('loading', 'ready') and self.process.poll() is None:
            return
        python, models = self.python(), glob.glob(MODELS.format(self.s.whisper_model))
        if python is None or not models:
            self.state = 'failed'
            self.why = f'model {self.s.whisper_model} not found' if python else 'faster-whisper not found'
            return
        self.answers = queue.Queue()
        flags = 0
        if os.name == 'nt':                 # no window of its own, and the robot's driving goes first
            flags = subprocess.CREATE_NO_WINDOW | subprocess.BELOW_NORMAL_PRIORITY_CLASS
        try:
            self.process = subprocess.Popen(
                [python, '-I', '-B', os.path.join(HERE, 'robot', 'whisper_helper.py'), os.path.dirname(models[0])],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, creationflags=flags)
        except OSError as error:
            self.state, self.why = 'failed', str(error)
            return
        self.state = 'loading'
        threading.Thread(target=self._read, args=(self.process, self.answers), daemon=True).start()

    def _read(self, process, answers):
        """Background: passes on the answers, and notes when the model is loaded or the program has ended."""
        for line in process.stdout:
            got = json.loads(line)
            if self.state == 'loading' and process is self.process:
                self.state, self.why = ('ready', '') if got.get('ready') else ('failed', got.get('error', ''))
            else:
                answers.put(got)
        if process is self.process and self.state != 'failed':
            self.state, self.why = 'failed', 'the Whisper program ended'
        answers.put({'error': 'the Whisper program ended'})

    def ask(self, sound, prompt, seconds=10.0):
        """What was said in this sound (16-bit, 16000 per second), or None if Whisper cannot tell now."""
        if self.state != 'ready':
            return None
        try:
            self.process.stdin.write(json.dumps({'bytes': len(sound), 'prompt': prompt}).encode('utf-8') + b'\n' + sound)
            self.process.stdin.flush()
            return self.answers.get(timeout=seconds).get('text')
        except (OSError, queue.Empty):
            self.stop('it did not answer')          # the next command starts it again
            return None

    def stop(self, why='stopped'):
        if self.process is not None:
            self.state, self.why = 'failed', why
            self.process.kill()


class Listener:
    def __init__(self, settings):
        self.s = settings
        self.model_dir = os.path.join(HERE, settings.voice_model_dir)
        self.model = None                   # Vosk's
        self.whisper = Whisper(settings)
        self.lock = threading.Lock()

    def start(self):
        """Loads both speech programs in the background, so that the first command does not have to wait."""
        self.whisper.start()
        threading.Thread(target=self._load_vosk, daemon=True).start()

    def close(self):
        self.whisper.stop()

    def _load_vosk(self):
        with self.lock:
            try:
                import vosk
                vosk.SetLogLevel(-1)
                if self.model is None:
                    self.model = vosk.Model(self.model_dir)
            except Exception:                        # available() says what is missing
                pass

    def available(self):
        """(True, '') if listening on this laptop can work, else (False, what is missing)."""
        try:
            import sounddevice  # noqa: F401
            import vosk  # noqa: F401
        except ImportError:
            return False, 'Voice needs: python -m pip install vosk sounddevice'
        if not os.path.isdir(self.model_dir):
            return False, f'Voice model missing: {self.s.voice_model_dir}'
        try:
            found = self.lock.locked() or self.microphone() is not None       # locked: it is listening right now
        except Exception as error:
            return False, f'Microphone: {error}'
        return (True, '') if found else (False, 'No laptop microphone found')

    def microphone(self):
        """Index of the microphone to record from: settings.voice_mic if set, else the laptop's own microphone."""
        import sounddevice as sd
        devices = [(i, d) for i, d in enumerate(sd.query_devices()) if d['max_input_channels'] > 0]
        apis = sd.query_hostapis()
        mme = [(i, d) for i, d in devices if apis[d['hostapi']]['name'] == 'MME'] or devices
        if self.s.voice_mic:
            for i, d in mme:
                if self.s.voice_mic.lower() in d['name'].lower():
                    return i
        laptop = [(i, d) for i, d in mme if not any(word in d['name'].lower() for word in NEVER_USE)]
        for i, d in laptop:                         # a built-in microphone first
            if 'microphone' in d['name'].lower():
                return i
        return laptop[0][0] if laptop else None

    def phrases(self, destinations):
        return sorted({spoken(name) for name in destinations} | {'follow the signs', 'stop'})

    def listen(self, destinations, busy=False, seconds=None):
        """Records one command, for at most `seconds`. Returns {'ok', 'texts', 'engine', 'error'}: texts holds what was
        heard, the most trusted first. busy: the robot is driving, so "stop" is what matters most."""
        def failed(why):
            return {'ok': False, 'texts': [], 'engine': '', 'error': why}
        ok, why = self.available()
        if not ok:
            return failed(why)
        if not self.lock.acquire(timeout=5.0):       # Vosk may still be loading
            return failed('Already listening')
        try:
            import sounddevice as sd
            import vosk
            self.whisper.start()                     # again, if it had stopped
            if self.model is None:
                vosk.SetLogLevel(-1)
                self.model = vosk.Model(self.model_dir)
            sd._terminate()                          # look again which microphones there are: the numbers change when
            sd._initialize()                         # the camera is plugged in or out
            device = self.microphone()
            if device is None:
                return failed('No laptop microphone found')
            sound = queue.Queue()
            with sd.RawInputStream(samplerate=RATE, blocksize=RATE // 10, device=device, dtype='int16', channels=1,
                                   callback=lambda data, *_: sound.put(bytes(data))):
                return self._understand(sound, destinations, busy, seconds or self.s.voice_listen_s)
        except Exception as error:                   # a microphone problem must never stop the dashboard
            return failed(f'Microphone: {error}')
        finally:
            self.lock.release()

    def _understand(self, sound, destinations, busy, seconds):
        """Listens until a command was said, or for `seconds`. sound: a queue of short pieces of sound."""
        import vosk
        vosk_ear = vosk.KaldiRecognizer(self.model, RATE, json.dumps(self.phrases(destinations) + ['[unk]']))
        # a hint for Whisper: the words to expect
        prompt = f'Robot commands: go to {", ".join(destinations)}, follow the signs, stop.'
        recorded, quick, text = b'', '', None        # quick: what Vosk heard, text: what Whisper heard
        while len(recorded) < seconds * RATE * 2:    # 2 bytes per sample
            piece = sound.get(timeout=3.0)
            recorded += piece
            if not vosk_ear.AcceptWaveform(piece):
                continue
            words = json.loads(vosk_ear.Result()).get('text', '')     # a pause: somebody has finished speaking
            quick = f'{quick} {self._known(words)}'.strip()
            if busy and 'stop' in quick.split():
                return {'ok': True, 'texts': ['stop'], 'engine': 'Vosk', 'error': ''}
            if words:
                text = self._ask_whisper(recorded, prompt)
                if COMMAND.search(quick if text is None else text):
                    break
        else:
            quick = f'{quick} {self._known(json.loads(vosk_ear.FinalResult()).get("text", ""))}'.strip()
            text = self._ask_whisper(recorded, prompt)
        if text is None:
            return {'ok': True, 'texts': [quick] if quick else [], 'engine': 'Vosk', 'error': ''}
        texts = [text] if text else []
        if 'stop' in quick.split():                  # "stop" counts whoever of the two heard it
            texts.append('stop')
        return {'ok': True, 'texts': texts, 'engine': 'Whisper', 'error': ''}

    def _ask_whisper(self, recorded, prompt):
        text = self.whisper.ask(recorded, prompt)
        return text if text is None else HINT_END.sub('', text)

    @staticmethod
    def _known(words):
        return ' '.join(w for w in words.split() if w != '[unk]')

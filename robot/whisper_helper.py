"""Turns speech into text with Whisper (faster-whisper). robot/voice.py starts this as a separate program.

It is separate so that it can run with another Python: the one that has faster-whisper installed
(named in models/whisper_python.txt). It loads the model once and then waits for questions. It never uses the internet.

    in  (stdin):   one line of JSON {"bytes": n, "prompt": "..."}, then n bytes of sound (16-bit, 16000 per second)
    out (stdout):  one line of JSON: {"ready": true} once loaded, then {"text": "..."} or {"error": "..."} per question

It ends by itself when the dashboard ends (its input closes).
"""
import json
import os
import sys


def main(model_dir):
    answers = os.fdopen(os.dup(1), 'wb')        # only the answers go out here...
    os.dup2(2, 1)                               # ...anything a library prints goes to the error output instead

    def answer(what):
        answers.write(json.dumps(what).encode('utf-8') + b'\n')
        answers.flush()

    try:
        import numpy as np
        from faster_whisper import WhisperModel
        model = WhisperModel(model_dir, device='cpu', compute_type='int8', cpu_threads=4, local_files_only=True)

        def understand(sound, prompt):
            parts, _info = model.transcribe(
                sound, language='en', beam_size=1, temperature=0.0, initial_prompt=prompt or None,
                condition_on_previous_text=False, without_timestamps=True, vad_filter=True)
            return ' '.join(p.text.strip() for p in parts if p.no_speech_prob < 0.6)

        understand(np.zeros(16000, np.float32), '')          # the first use is slow: do it now
    except Exception as error:
        answer({'error': f'{type(error).__name__}: {error}'})
        return
    answer({'ready': True})
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            return
        question = json.loads(line)
        sound = sys.stdin.buffer.read(question['bytes'])
        try:
            answer({'text': understand(np.frombuffer(sound, np.int16).astype(np.float32) / 32768, question['prompt'])})
        except Exception as error:
            answer({'error': f'{type(error).__name__}: {error}'})


if __name__ == '__main__':
    main(sys.argv[1])

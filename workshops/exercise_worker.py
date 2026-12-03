"""Bounded exercise subprocess. JSON on stdin/stdout; no notebook namespace.

This contains ordinary learner mistakes, not adversarial Python or native code.
The parent supplies the wall-clock deadline and kills/reaps a timed-out worker.
"""
import contextlib
import io
import json
from pathlib import Path
import sys

sys.dont_write_bytecode = True
REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
SOURCE_LIMIT = 65536
INPUT_LIMIT = 262144
OUTPUT_LIMIT = 32768


class CapturedOutput(io.TextIOBase):
    def __init__(self):
        self.parts = []
        self.size = 0
        self.overflow = False

    def writable(self):
        return True

    def write(self, text):
        data = str(text).encode('utf-8', errors='replace')
        available = max(0, OUTPUT_LIMIT - self.size)
        self.parts.append(data[:available])
        self.size += min(available, len(data))
        self.overflow |= len(data) > available
        return len(text)

    def value(self):
        text = b''.join(self.parts).decode('utf-8', errors='replace')
        return text + ('\n[exercise output truncated]' if self.overflow else '')


def evaluate(request):
    from workshops.offline import OfflineGuard, OfflineViolation
    source, inputs, check = request['source'], request['inputs'], request['check']
    if not isinstance(source, str) or len(source.encode('utf-8')) > SOURCE_LIMIT:
        return {'status': 'source-limit', 'output': ''}
    if len(json.dumps(inputs).encode('utf-8')) > INPUT_LIMIT:
        return {'status': 'input-limit', 'output': ''}
    if not isinstance(check, str) or len(check.encode('utf-8')) > SOURCE_LIMIT:
        return {'status': 'checker-error', 'output': ''}
    output = CapturedOutput()
    status, message = 'passed', ''
    with contextlib.redirect_stdout(output), contextlib.redirect_stderr(output):
        with OfflineGuard(REPO, Path(request['runtime']), allow_sdk_imports=False):
            namespace = {'inputs': inputs, '__name__': '__exercise__'}
            try:
                learner = compile(source, '<learner exercise>', 'exec')
            except SyntaxError as exc:
                status, message = 'syntax-error', str(exc)[:1000]
            else:
                try:
                    exec(learner, namespace)
                except OfflineViolation as exc:
                    status, message = 'guard-error', str(exc)[:1000]
                except NotImplementedError as exc:
                    status, message = 'unfinished', str(exc)[:1000]
                except BaseException as exc:
                    status, message = 'runtime-error', type(exc).__name__ + ': ' + str(exc)[:1000]
                else:
                    try:
                        checker = compile(check, '<exercise invariant>', 'exec')
                    except BaseException as exc:
                        status, message = 'checker-error', str(exc)[:1000]
                    else:
                        try:
                            exec(checker, namespace)
                        except OfflineViolation as exc:
                            status, message = 'guard-error', str(exc)[:1000]
                        except BaseException as exc:
                            status, message = 'incorrect', type(exc).__name__ + ': ' + str(exc)[:1000]
    if output.overflow:
        status = 'output-limit'
    return {'status': status, 'message': message, 'output': output.value()}


def main():
    try:
        raw = sys.stdin.buffer.read(524289)
        if len(raw) > 524288:
            raise ValueError('Worker request exceeds transport limit')
        result = evaluate(json.loads(raw))
    except BaseException as exc:
        result = {'status': 'protocol-error', 'message': type(exc).__name__ + ': ' + str(exc)[:1000], 'output': ''}
    sys.stdout.write(json.dumps(result, ensure_ascii=True))
    sys.stdout.flush()


if __name__ == '__main__':
    main()

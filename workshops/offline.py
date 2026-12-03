"""Scoped accidental-effects guards for the offline workshop.

Install before production imports. This is not a security sandbox for hostile
Python or native code. In particular it cannot police existing file descriptors.
"""

import builtins
import importlib
import ipaddress
import os
from pathlib import Path
import socket
import subprocess
import sys
from contextlib import ExitStack
from unittest.mock import patch


class OfflineViolation(RuntimeError):
    """A lesson attempted an operation outside the offline contract."""


_ACTIVE = False
MODEL_MODULES = frozenset({
    'sentence_transformers', 'transformers', 'torch', 'torch_npu',
    'huggingface_hub', 'voyageai', 'chromadb',
})
CREDENTIAL_MARKERS = ('KEY', 'TOKEN', 'SECRET', 'PASSWORD', 'CREDENTIAL')


def _inside(path, root):
    return Path(path).resolve().is_relative_to(root)


def _denied(*args, **kwargs):
    raise OfflineViolation('Model, service or launcher disabled in the offline course')


def _blocked_module(name, allow_sdk_imports=True):
    root = name.split('.', 1)[0]
    return root in MODEL_MODULES or (root == 'anthropic' and not allow_sdk_imports)


class OfflineGuard:
    """Use ``with OfflineGuard(repo, runtime):`` before importing rag_cake3.

    runtime must already exist outside repo. Kernel ports must come from the
    current connection file, never a general loopback-network allowance.
    """

    def __init__(self, repo, runtime, kernel_ports=(), allow_sdk_imports=True):
        self.repo = Path(repo).resolve()
        self.runtime = Path(runtime).resolve()
        self.kernel_ports = frozenset(int(p) for p in kernel_ports)
        self.allow_sdk_imports = allow_sdk_imports
        if any(p < 1 or p > 65535 for p in self.kernel_ports):
            raise ValueError('Invalid kernel port')
        if self.runtime.is_relative_to(self.repo) or not self.runtime.is_dir():
            raise ValueError('Runtime must be an existing directory outside the candidate')
        self._stack = ExitStack()
        self._auditing = False

    def _write_path(self, value, dir_fd=-1):
        if dir_fd not in (-1, None):
            raise OfflineViolation('Directory-relative writes are not supported')
        if isinstance(value, int):
            raise OfflineViolation('Opening file descriptors for writes is not supported')
        try:
            allowed = _inside(os.fsdecode(value), self.runtime)
        except (TypeError, ValueError):
            allowed = False
        if not allowed:
            raise OfflineViolation('Filesystem mutation outside lesson runtime')

    def _address(self, address):
        if not isinstance(address, tuple) or len(address) < 2:
            raise OfflineViolation('Non-kernel socket destination')
        host, port = address[:2]
        try:
            local = ipaddress.ip_address(host).is_loopback
        except ValueError:
            local = False
        if not local or port not in self.kernel_ports:
            raise OfflineViolation('Outbound socket disabled; only listed kernel ports are allowed')

    def _worker_allowed(self, argv, kwargs=None):
        # V may use this exact stdin/stdout worker launch. No shell, -c, -m,
        # extra arguments, other interpreter or benchmark launcher is permitted.
        expected = [sys.executable, '-B', str(self.repo / 'workshops/exercise_worker.py')]
        return (
            isinstance(argv, (list, tuple)) and list(argv) == expected
            and not (kwargs or {}).get('shell', False)
            and (kwargs or {}).get('executable') is None
        )

    def _audit(self, event, args):
        if not self._auditing:
            return
        if event == 'open':
            path, mode, flags = args
            writing = bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND))
            if writing or (mode and any(c in mode for c in 'wax+')):
                self._write_path(path)
        elif event in {'os.mkdir', 'os.remove', 'os.rmdir', 'os.chmod', 'os.chown', 'os.utime'}:
            # Audit signatures vary; reject explicit dir_fd where supplied.
            self._write_path(args[0])
            if event in {'os.remove', 'os.rmdir'} and len(args) > 1:
                if args[1] not in (-1, None):
                    raise OfflineViolation('Directory-relative mutation disabled')
            if event == 'os.mkdir' and len(args) > 2:
                if args[2] not in (-1, None):
                    raise OfflineViolation('Directory-relative mutation disabled')
        elif event in {'os.rename', 'os.link'}:
            self._write_path(args[0], args[2] if len(args) > 2 else -1)
            self._write_path(args[1], args[3] if len(args) > 3 else -1)
        elif event == 'os.symlink':
            raise OfflineViolation('Symlink creation disabled in lesson runtime')
        elif event == 'socket.connect':
            self._address(args[1])
        elif event == 'socket.sendto':
            self._address(args[-1])
        elif event == 'socket.getaddrinfo':
            raise OfflineViolation('DNS resolution disabled in the offline course')
        elif event == 'subprocess.Popen':
            executable, argv, cwd, env = args
            if executable != sys.executable or not self._worker_allowed(argv):
                raise OfflineViolation('Process launcher disabled')
            if cwd is not None and not _inside(cwd, self.runtime):
                raise OfflineViolation('Worker cwd must be external runtime')
        elif event in {'os.system', 'os.fork', 'os.forkpty', 'os.exec', 'os.posix_spawn', 'pty.spawn'}:
            raise OfflineViolation('Shell/process launcher disabled')

    def __enter__(self):
        global _ACTIVE
        if _ACTIVE:
            raise OfflineViolation('Offline contexts cannot be nested')
        _ACTIVE = True
        stack = self._stack
        try:
            stack.enter_context(patch.object(sys, 'dont_write_bytecode', True))
            # Resolve the isolated checkout's src layout even when the caller
            # has not supplied PYTHONPATH. Replace the list only within this
            # context; ExitStack restores the original object on every exit.
            stack.enter_context(patch.object(
                sys, 'path', [str(self.repo / 'src'), *sys.path]
            ))
            environment = {
                k: v for k, v in os.environ.items()
                if not any(marker in k.upper() for marker in CREDENTIAL_MARKERS)
            }
            # Preserve caller configuration before adding teaching values.
            # Config evaluates scalar dataclass defaults once, at import time.
            # Credentials stay excluded from both scoped environments.
            production_environment = environment.copy()
            environment.update({
                'CAKE3_ROOT': str(self.runtime / 'cake3'),
                'VECTOR_BACKEND': 'numpy',
                'EMBEDDING_MODEL': 'workshop-toy-lexical-v1',
                'RERANKER_MODEL': 'workshop-fixed-reranker-v1',
                'EMBEDDING_DEVICE': 'cpu',
                'ENABLE_RERANK': '0', 'ENABLE_ROUTING': '0',
                'ENABLE_OPTIMIZATION': '0', 'OPTIMIZATION_RESERVE': '0',
                'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1',
                'PYTHONDONTWRITEBYTECODE': '1',
                'TMPDIR': str(self.runtime),
                'XDG_CACHE_HOME': str(self.runtime / 'cache'),
                'JUPYTER_RUNTIME_DIR': str(self.runtime / 'jupyter'),
                'IPYTHONDIR': str(self.runtime / 'ipython'),
                'OMP_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
                'MKL_NUM_THREADS': '1', 'BLAS_THREAD_CAP': '1',
            })
            stack.enter_context(patch.dict(os.environ, environment, clear=True))
            # Importing dotenv itself does not discover or read an environment file.
            import dotenv
            import dotenv.main
            for module in (dotenv, dotenv.main):
                stack.enter_context(patch.object(module, 'load_dotenv', return_value=False))
                stack.enter_context(patch.object(module, 'find_dotenv', return_value=''))
            original_import = builtins.__import__
            original_import_module = importlib.import_module

            def guarded_import(name, *args, **kwargs):
                if _blocked_module(name, self.allow_sdk_imports):
                    _denied()
                return original_import(name, *args, **kwargs)

            def guarded_import_module(name, package=None):
                if _blocked_module(name, self.allow_sdk_imports):
                    _denied()
                return original_import_module(name, package)

            stack.enter_context(patch.object(builtins, '__import__', guarded_import))
            stack.enter_context(patch.object(importlib, 'import_module', guarded_import_module))
            original_popen = subprocess.Popen

            def guarded_popen(argv, *args, **kwargs):
                if not self._worker_allowed(argv, kwargs):
                    _denied()
                if args:
                    raise OfflineViolation('Use keyword arguments for the exercise worker')
                cwd = kwargs.get('cwd')
                if cwd is None or not _inside(cwd, self.runtime):
                    raise OfflineViolation('Worker cwd must be external runtime')
                return original_popen(argv, **kwargs)

            stack.enter_context(patch.object(subprocess, 'Popen', guarded_popen))
            stack.enter_context(patch.object(os, 'system', _denied))
            stack.enter_context(patch.object(os, 'popen', _denied))
            # Active audit hooks are scoped logically; Python cannot remove hooks.
            # Inactive hooks immediately return and retain no environment secrets.
            sys.addaudithook(self._audit)
            self._auditing = True
            if self.allow_sdk_imports:
                import anthropic
                for name in ('Anthropic', 'AsyncAnthropic', 'AnthropicBedrock',
                             'AsyncAnthropicBedrock', 'AnthropicVertex', 'AsyncAnthropicVertex'):
                    if hasattr(anthropic, name):
                        stack.enter_context(patch.object(anthropic, name, _denied))
            # Fresh production imports must capture caller defaults, not the
            # temporary teaching environment. Config captures dataclass defaults;
            # embedder captures DEVICE and _BLAS_THREAD_CAP at module scope.
            # Dotenv suppression and all effect guards remain active. Neither
            # module constructs a model or opens a corpus during import.
            # embedder's thread-variable setdefault calls stay inside this inner
            # environment scope. Cached modules retain their existing values.
            with patch.dict(os.environ, production_environment, clear=True):
                cfg_module = importlib.import_module('rag_cake3.config')
                importlib.import_module('rag_cake3.embedder')
            original_init = cfg_module.Config.__init__
            safe_defaults = {
                'cake3_root': self.runtime / 'cake3',
                'chroma_path': self.runtime / 'index' / 'chroma',
                'vector_backend': 'numpy',
                'embedding_model': 'workshop-toy-lexical-v1',
                'reranker_model': 'workshop-fixed-reranker-v1',
                'generation_model': 'workshop-captured-response',
                'enable_rerank': False, 'enable_routing': False,
                'enable_optimization': False, 'optimization_reserve': 0,
            }

            def safe_init(instance, **kwargs):
                original_init(instance, **(safe_defaults | kwargs))
                if not _inside(instance.cake3_root, self.runtime):
                    raise OfflineViolation('Config corpus must be in lesson runtime')
                if not _inside(instance.chroma_path, self.runtime):
                    raise OfflineViolation('Config index must be in lesson runtime')
                if instance.vector_backend != 'numpy':
                    raise OfflineViolation('Default course uses the NumPy backend')

            stack.enter_context(patch.object(cfg_module.Config, '__init__', safe_init))
            # Mutate the existing singleton so cached production-module aliases
            # also see safe values. Its snapshot now contains caller values even
            # on a fresh import. Restore the same object's fields on every exit;
            # retain the class so production default arguments keep their aliases.
            previous = vars(cfg_module.config).copy()
            stack.callback(lambda: vars(cfg_module.config).update(previous))
            for name, value in safe_defaults.items():
                setattr(cfg_module.config, name, value)
            return self
        except BaseException:
            self.__exit__(*sys.exc_info())
            raise

    def __exit__(self, exc_type, exc, tb):
        global _ACTIVE
        self._auditing = False
        try:
            return self._stack.__exit__(exc_type, exc, tb)
        finally:
            _ACTIVE = False

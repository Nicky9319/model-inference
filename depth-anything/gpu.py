"""GPU runs on Modal, for server.py. The Modal app is in app.py.

The app is ephemeral and starts with the first GPU run, so a page used only on the CPU never touches it.
"""

import atexit
import threading

import modal

from app import BY_KEY, app, downloaded, run_on_gpu

LOCK = threading.Lock()
RUNNING = None
ready = set()


def start(again: bool = False):
    global RUNNING
    with LOCK:
        if RUNNING and again:
            stop()
        if not RUNNING:
            context = app.run()
            context.__enter__()
            RUNNING = context


def stop():
    global RUNNING
    if RUNNING:
        context, RUNNING = RUNNING, None
        try:
            context.__exit__(None, None, None)
        except Exception as error:  # already gone, say after the laptop slept
            print(f"stopping the Modal app: {type(error).__name__}: {error}", flush=True)


atexit.register(stop)


def refresh() -> set:
    """Keys of the models whose weights are in a Volume."""
    ready.update(downloaded())
    return ready


def run(key: str, images: list, options: dict) -> dict:
    start()
    try:
        return run_on_gpu(key, images, options, ready)
    except (modal.exception.NotFoundError, modal.exception.ConflictError, modal.exception.ClientClosed):
        start(again=True)  # the app was stopped under us: start a new one, once
        return run_on_gpu(key, images, options, ready)

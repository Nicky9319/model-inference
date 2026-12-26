# Chat page for the CPU models

    python3 server.py        # then open http://127.0.0.1:8098

Pick a model, press Start, and chat. Images can be dropped, pasted (Ctrl+V) or chosen.
The Reasoning box applies per message (not available for LFM2.5-VL).

Under each reply:

- input and output tokens, and output tokens per second
- time to the first token and total time (a repeated prompt is faster because the server caches it)
- CPU cores used on average, and CPU-seconds, for that model's container
- peak memory of that container, including the model weights read from disk

Stop the models you are not using before comparing speeds or when memory is short.

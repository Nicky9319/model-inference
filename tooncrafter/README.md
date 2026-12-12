# ToonCrafter on Docker and Vast.ai

This folder documents how to run ToonCrafter using the Docker image
[`maximofn/tooncrafter:1.0.1`](https://hub.docker.com/r/maximofn/tooncrafter).

The Gradio application listens on port `7860` inside the container.

The commands in this guide are also bundled in
[`run_tooncrafter.sh`](./run_tooncrafter.sh).

Make the script executable once:

```bash
chmod +x run_tooncrafter.sh
```

## Pull the image

```bash
docker pull maximofn/tooncrafter:1.0.1
```

## Start the container

The complete pull, container startup, and ToonCrafter launch flow can be run
with:

```bash
./run_tooncrafter.sh run
```

The equivalent manual commands are shown below.

Start the container in the background with GPU access and expose Gradio's
port:

```bash
docker run -d \
  --gpus all \
  --name tooncrafter \
  -p 7860:7860 \
  maximofn/tooncrafter:1.0.1 \
  sleep infinity
```

Check that the container is running:

```bash
docker ps
```

## Start ToonCrafter inside the container

Open a shell in the running container:

```bash
docker exec -it tooncrafter bash
```

Run the Gradio application from inside the container:

```bash
#!/bin/bash

set -e

cd /tooncrafter

export GRADIO_SERVER_NAME=0.0.0.0
export GRADIO_SERVER_PORT=7860
export PYTHONUNBUFFERED=1

nvidia-smi

python3 -u gradio_app.py
```

Keep this shell open so the Gradio process continues running. Once the
application starts, it should be available at:

```text
http://127.0.0.1:7860
```

To inspect the container from another terminal:

```bash
docker ps
docker exec -it tooncrafter bash
```

The live ToonCrafter output is shown in the shell where `python3 -u
gradio_app.py` is running.

Stop and remove the container when finished:

```bash
docker stop tooncrafter
docker rm tooncrafter
```

## Run on Vast.ai

On Vast.ai, create or start a GPU instance using the image
`maximofn/tooncrafter:1.0.1`. Make sure SSH access is enabled and that the
instance exposes or forwards port `7860` as needed.

After the instance is running, connect to it with SSH and start the container
and the ToonCrafter application using the commands above. Replace the
placeholders in the following command with the SSH port and public IP address
shown by Vast.ai:

```bash
ssh -i ~/.ssh/vastai_ed25519 \
  -p <SSH_PORT> \
  -L 7860:127.0.0.1:7860 \
  -N root@<VM_IP>
```

After starting ToonCrafter on the VM, the same tunnel can be opened with the
script:

```bash
./run_tooncrafter.sh tunnel <SSH_PORT> <VM_IP>
```

To use local port `7861` instead:

```bash
./run_tooncrafter.sh tunnel <SSH_PORT> <VM_IP> 7861
```

Keep this SSH command running. It forwards the remote ToonCrafter Gradio port
to port `7860` on the local machine. Then open the following URL locally:

```text
http://127.0.0.1:7860
```

If local port `7860` is already in use, choose another local port while still
forwarding to remote port `7860`, for example:

```bash
ssh -i ~/.ssh/vastai_ed25519 \
  -p <SSH_PORT> \
  -L 7861:127.0.0.1:7860 \
  -N root@<VM_IP>
```

Then open `http://127.0.0.1:7861` in the local browser.

## Troubleshooting

- Confirm GPU visibility inside the container with `nvidia-smi`.
- Confirm that ToonCrafter is listening on `0.0.0.0:7860`, not only on
  `127.0.0.1`.
- Check the application output with `docker logs -f tooncrafter`.
- Confirm that the SSH tunnel remains open while using the local Gradio URL.

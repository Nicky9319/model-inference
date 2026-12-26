# CLIPasso with a CUDA build of diffvg. Built by Modal (see app.py). Untested: not yet built.
# CUDA 11 "devel" image: it has nvcc, which diffvg's old FindCUDA build needs.
FROM nvidia/cuda:11.8.0-devel-ubuntu22.04

RUN apt-get update && apt-get install -y --no-install-recommends \
      git build-essential curl libgl1 libglib2.0-0 ca-certificates \
 && rm -rf /var/lib/apt/lists/*

# Ubuntu 22.04 ships Python 3.10, which this Modal client rejects, so bring Python 3.11.
RUN curl -fsSL -o /tmp/miniforge.sh https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh \
 && bash /tmp/miniforge.sh -b -p /opt/conda \
 && /opt/conda/bin/conda create -y -p /opt/py python=3.11 \
 && rm /tmp/miniforge.sh
ENV PATH=/opt/py/bin:$PATH

RUN python -m pip install -U "pip<25" "setuptools<70" wheel \
 && python -m pip install torch==2.0.1 torchvision==0.15.2 --index-url https://download.pytorch.org/whl/cu118 \
 && python -m pip install "cmake==3.26.4" "numpy<1.24" "scipy<1.12" "scikit-image<0.22" "matplotlib<3.9" "pandas<2.1" \
      imageio ftfy regex tqdm ipython wandb gdown svgwrite svgpathtools cssutils numba torch-tools

RUN git clone https://github.com/BachiLi/diffvg /opt/diffvg \
 && cd /opt/diffvg && git checkout 85802a71fbcc72d79cb75716eb4da4392fd09532 \
 && git submodule update --init --recursive \
 && git -C pybind11 fetch --tags -q && git -C pybind11 checkout -q v2.11.1 \
 && sed -i 's/COMPONENTS Development REQUIRED/COMPONENTS Interpreter Development REQUIRED/' CMakeLists.txt \
 && Python_ROOT_DIR=/opt/py CMAKE_PREFIX_PATH=/opt/py DIFFVG_CUDA=1 python setup.py install \
 && cd / && python -c "import pydiffvg"

RUN git clone https://github.com/yael-vinker/CLIPasso /opt/CLIPasso \
 && cd /opt/CLIPasso && git checkout 92262f702b6592b6c25c80def6284ad06225eadd \
 && sed -i 's/^pad = F\._pad$/pad = F.pad/' CLIP_/clip/auxilary.py

# Auto mode: PATIENCE=N stops a run after N iterations without a better eval loss.
RUN python -c "p='/opt/CLIPasso/painterly_rendering.py'; s=open(p).read(); a='        if counter == 0 and args.attention_init:'; assert s.count(a)==1; open(p,'w').write(s.replace(a, '        if int(os.environ.get(\"PATIENCE\", 0)) and epoch - best_iter >= int(os.environ[\"PATIENCE\"]):\\n            break\\n\\n' + a))"

# Append every eval loss to loss.txt, so the page can draw the curve while a run is going.
RUN python -c "p='/opt/CLIPasso/painterly_rendering.py'; s=open(p).read(); a='configs_to_save[\"loss_eval\"].append(loss_eval.item())'; assert s.count(a)==1; open(p,'w').write(s.replace(a, a + '; print(loss_eval.item(), file=open(args.output_dir + \"/loss.txt\", \"a\"), flush=True)'))"

# Object masking is off in every run here, and nothing reads U2Net's mask then, so skip U2Net and its weights.
RUN cd /opt/CLIPasso \
 && sed -i '/masked_im, mask = utils.get_mask_u2net/{N;N;s/.*/    mask = None/}' painterly_rendering.py \
 && ! grep -q "get_mask_u2net\|masked_im" painterly_rendering.py

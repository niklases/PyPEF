FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y \
    build-essential \
    gcc \
    g++ \
    && rm -rf /var/lib/apt-get/lists/*

COPY requirements.txt /app/
RUN pip install --upgrade pip && \
    pip install --no-cache-dir -r requirements.txt

# Preload and store PLMs in cache, increases image size by ~ 10 GBs, saves models
# to /root/.cache/huggingface/hub/ inside the Docker image.
# Comment for skipping caching e.g., for mounting your own cache directories
# or downloading weights every new docker run.
# Loading ProSST runs its remote modeling code, which decorates functions with
# torch.jit.script at import time; torch >= 2.16 no longer has it. PyPEF itself
# installs a no-op fallback (pypef/utils/torch_compat.py), but pypef/ is copied only
# below, to keep this ~10 GB layer cached across code changes, so the same fallback
# is inlined here.
# The revisions are the ones pinned in pypef/plm/utils.py (PINNED_REVISIONS), so that
# the image caches exactly what PyPEF loads and runs offline; keep both in sync
# (tests/test_plm_revisions.py). ProSST's modeling code is executed from the Hub
# (trust_remote_code=True), so pinning it also fixes which code the image contains.
ARG PROSST_REVISION=e94ffee7846d7f55c1bf5efa8ec7372a336ac4b8
ARG ESM2_REVISION=08e4846e537177426273712802403f7ba8261b6c
ARG ESM1V_REVISION=0b00fd112e63f6b5e70a9cd8484d4e660312ce70
RUN python -c "import torch; \
    hasattr(torch.jit, 'script') or setattr(torch.jit, 'script', \
        lambda obj=None, *args, **kwargs: obj if callable(obj) else (lambda func: func)); \
    from transformers import AutoModel, AutoModelForMaskedLM, AutoTokenizer; \
    AutoModelForMaskedLM.from_pretrained('AI4Protein/ProSST-2048', trust_remote_code=True, revision='$PROSST_REVISION'); \
    AutoTokenizer.from_pretrained('AI4Protein/ProSST-2048', trust_remote_code=True, revision='$PROSST_REVISION'); \
    AutoModelForMaskedLM.from_pretrained('facebook/esm2_t33_650M_UR50D', revision='$ESM2_REVISION'); \
    AutoTokenizer.from_pretrained('facebook/esm2_t33_650M_UR50D', revision='$ESM2_REVISION'); \
    AutoModelForMaskedLM.from_pretrained('facebook/esm1v_t33_650M_UR90S_3', revision='$ESM1V_REVISION'); \
    AutoTokenizer.from_pretrained('facebook/esm1v_t33_650M_UR90S_3', revision='$ESM1V_REVISION')"

# Copy application code after pip install
COPY run.py /app/
COPY pypef/ /app/pypef/

RUN ["python", "-c", "import torch;print(torch.__version__)"]

# PyPEF torch.compile's the ProSST structure quantizer, i.e. Triton generates the
# GPU kernels. Triton 3.10 switches the default of its floating-point fusion from
# enabled to disabled, which changes the quantizer's numerics (and thus ProSST
# scores) between Triton versions. Pinning it keeps results comparable and
# silences Triton's TRITON_DEFAULT_FP_FUSION warning.
ENV TRITON_DEFAULT_FP_FUSION=1

# Same environment as CI uses for its seeded runs and golden Spearman values:
# a fixed hash seed and a deterministic cuBLAS workspace, so repeated runs of
# the same command inside the container give identical results.
ENV PYTHONHASHSEED=42
ENV CUBLAS_WORKSPACE_CONFIG=:4096:8

EXPOSE 5000

# Not defining CMD["python", "/app/run.py"] as CMD/ENTRYPOINT herein 
# but "standard" /bin/bash terminal.
CMD ["/bin/bash"]

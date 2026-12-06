# Components and licences

What this repository contains, what it fetches and what it depends on, with the licence of each part. The notice
and disclaimer for the whole project are in [`NOTICE.md`](../NOTICE.md); the licence of LoRD's own code is
[`LICENSE`](../LICENSE) (Apache-2.0). Licence texts of code copied into the repository under other terms are in this
folder. `LicenseRef-...` marks a licence that has no SPDX identifier.

## A. LoRD code

| Component | Licence | Notes |
|---|---|---|
| LoRD (lord/, configs/, scripts/, planning/ own files) | Apache-2.0 | One exception: lord/models/lss_bev.py (see B). |

## B. Third-party code copied or adapted into this repository

| Component | Version | Via | Licence | Where in this repository |
|---|---|---|---|---|
| lift-splat-shoot (derived: Up, BevEncode) | 830230a | valeoai/LaRa | LicenseRef-NVIDIA-LSS | lord/models/lss_bev.py: Up, BevEncode |
| lightning-hydra-template (pylogger) | bddbc24 | - | MIT | lord/utils/pylogger.py (identical) |
| NVlabs/GTRS (vendored) | 92a740d | - | Apache-2.0 | planning/navsim/overlay/navsim/agents/{gtrs_dense,backbones,transfuser,utils}; planning/nav123d/lord_agents/gtrs_dense |
| NAVSIM TransFuser agent (via GTRS) | 92a740d | GTRS | Apache-2.0 | planning/navsim/overlay/navsim/agents/transfuser/*.py |
| memory-efficient-attention-pytorch (via GTRS attn.py) | 92a740d | GTRS | MIT | planning/navsim/overlay/navsim/agents/utils/attn.py; planning/nav123d/lord_agents/gtrs_dense/attn.py |
| StreamPETR / mmdetection positional encoding (via GTRS nerf.py) | 92a740d | GTRS | Apache-2.0 | planning/navsim/overlay/navsim/agents/utils/nerf.py |
| VoVNet backbone (via GTRS vov.py) | 92a740d | GTRS | Apache-2.0 | planning/navsim/overlay/navsim/agents/backbones/vov.py |
| valeoai/DrivoR decoder (vendored) | 62ec73d | - | Apache-2.0 | planning/nav123d/lord_agents/drivor_decoder/*.py |
| timm layers (via DrivoR timm_layers.py) | unknown timm version | - | Apache-2.0 | planning/nav123d/lord_agents/drivor_decoder/timm_layers.py |
| NVlabs/alpasim sample driver and scorer (adapted) | 2023534 / 1b024f0 | - | Apache-2.0 | planning/alpasim/rig_driver/{driver,batch_worker,navigation,trajectory}.py; planning/alpasim/eval_fix/ground_truth_1b024f0.py |
| patch to DrivoR / NAVSIM v1 / nuplan-devkit (lord.patch) | against DrivoR 62ec73d | - | Apache-2.0 | planning/navsim/lord.patch |
| patch to py123d (py123d_a63e5a2.patch) | against a63e5a2 | - | Apache-2.0 | patches/py123d_a63e5a2.patch |

Licence texts of this section:

- Apache-2.0: [`LICENSE`](../LICENSE). The notices of the code vendored from NVlabs/GTRS are in
  `planning/navsim/overlay/navsim/agents/gtrs_dense/THIRD_PARTY_LICENSES`.
- LicenseRef-NVIDIA-LSS: [`NVIDIA-LSS.txt`](NVIDIA-LSS.txt), the NVIDIA Source Code License for Lift, Splat, Shoot
  (non-commercial use only).
- MIT: [`MIT-lightning-hydra-template.txt`](MIT-lightning-hydra-template.txt) and
  [`MIT-memory-efficient-attention-pytorch.txt`](MIT-memory-efficient-attention-pytorch.txt).

## C. External projects fetched at setup

| Project | Version | Licence | Fetched by |
|---|---|---|---|
| kyutai-labs/ovie | 20f8ce2 | LicenseRef-MIT-claimed-no-text | external/ovie (not committed) |
| kesai-labs/py123d | 0.5.1 (a63e5a2) + patch | Apache-2.0 | external/py123d (not committed) |
| valeoai/DrivoR (NAVSIM v1 fork, includes nuplan-devkit) | 62ec73d | Apache-2.0 | external/DrivoR (not committed) |
| NVlabs/alpasim (e2e_challenge) + MTGS renderer | 2023534 | Apache-2.0 | ALPASIM_REPO (not committed) |
| nav123d | unpinned | LicenseRef-Unknown | NAV123D_DEVKIT_ROOT (not committed) |
| facebookresearch/dinov2 (torch.hub code) | main branch, unpinned | Apache-2.0 | lord/models/tokenizer.py (_hub_dinov2) |

## D. Python dependencies

### D. BSD family (82)

| Package | Version | Direct? | Required by | Licence |
|---|---|---|---|---|
| antlr4-python3-runtime | 4.9.3 | no | hydra-core, omegaconf | LicenseRef-BSD-unspecified |
| appnope | 1.0.0 | no | ipykernel | BSD-2-Clause |
| babel | 2.18.0 | no | jupyterlab-server | BSD-3-Clause |
| click | 8.5.1 | no | huggingface-hub, ray, wandb | BSD-3-Clause |
| cloudpickle | 3.1.3 | no | joblib | BSD-3-Clause |
| colorama | 0.4.6 | no | colorful, colorlog, ipython, pytest, tqdm | LicenseRef-BSD-unspecified |
| comm | 0.2.3 | no | ipykernel | BSD-3-Clause |
| contourpy | 1.3.2 | no | matplotlib | BSD-3-Clause |
| cycler | 0.12.1 | no | matplotlib | BSD-3-Clause |
| decorator | 5.3.1 | no | ipython | BSD-2-Clause |
| descartes | 1.1.0 | no | nuscenes-devkit | LicenseRef-BSD-unspecified |
| embreex | 4.4.0.post1 | no | trimesh[easy] | BSD-2-Clause |
| fastjsonschema | 2.22.3 | no | nbformat | BSD-3-Clause |
| fsspec | 2026.9.0 | no | huggingface-hub, lightning, pytorch-lightning, torch | BSD-3-Clause |
| geopandas | 1.1.4 | no | py123d | BSD-3-Clause |
| httpcore | 1.0.9 | no | httpx | BSD-3-Clause |
| httpx | 0.28.1 | no | cwevals, huggingface-hub, jupyterlab, trimesh[easy] | BSD-3-Clause |
| idna | 3.20 | no | anyio, httpx, jsonschema[format-nongpl], requests, yarl | BSD-3-Clause |
| imageio | 2.38.0 | no | viser | BSD-2-Clause |
| ipykernel | 7.3.0 | no | jupyterlab | BSD-3-Clause |
| ipython | 8.39.0 | no | ipykernel | BSD-3-Clause |
| jinja2 | 3.1.6 | no | jupyter-server, jupyterlab, jupyterlab-server, nbconvert, torch | LicenseRef-BSD-unspecified |
| joblib | 1.6.0 | no | scikit-learn | BSD-3-Clause |
| jsonpointer | 3.12 | no | jsonschema[format-nongpl] | BSD-3-Clause |
| jupyter-client | 8.10.0 | no | ipykernel, jupyter-server, nbclient | BSD-3-Clause |
| jupyter-core | 5.9.1 | no | ipykernel, jupyter-builder, jupyter-client, jupyter-server, jupyterlab, nbclient, nbconvert, nbformat | BSD-3-Clause |
| jupyter-events | 0.12.1 | no | jupyter-server | BSD-3-Clause |
| jupyter-lsp | 2.3.1 | no | jupyterlab | BSD-3-Clause |
| jupyter-server | 2.21.1 | no | jupyter-lsp, jupyterlab, jupyterlab-server, notebook, notebook-shim | BSD-3-Clause |
| jupyter-server-terminals | 0.5.4 | no | jupyter-server | BSD-3-Clause |
| jupyterlab | 4.6.6 | no | notebook | BSD-3-Clause |
| jupyterlab-pygments | 0.3.0 | no | nbconvert | BSD-3-Clause |
| jupyterlab-server | 2.28.1 | no | jupyterlab, notebook | BSD-3-Clause |
| kiwisolver | 1.5.1 | no | matplotlib | BSD-3-Clause |
| laspy | 2.7.0 | no | py123d | BSD-2-Clause |
| lxml | 6.1.3 | no | trimesh[easy], yourdfpy | BSD-3-Clause |
| markupsafe | 3.0.4 | no | jinja2, nbconvert | BSD-3-Clause |
| matplotlib-inline | 0.2.2 | no | ipykernel, ipython | BSD-3-Clause |
| mistune | 3.4.0 | no | nbconvert | BSD-3-Clause |
| mpmath | 1.3.0 | no | sympy | LicenseRef-BSD-unspecified |
| msgspec | 0.22.0 | no | viser | BSD-3-Clause |
| nbclient | 0.11.0 | no | nbconvert | BSD-3-Clause |
| nbconvert | 7.17.2 | no | jupyter-server | BSD-3-Clause |
| nbformat | 5.11.1 | no | jupyter-server, nbclient, nbconvert | BSD-3-Clause |
| nest-asyncio2 | 1.7.4 | no | ipykernel | LicenseRef-BSD-unspecified |
| networkx | 3.4.2 | no | py123d, torch, trimesh[easy] | LicenseRef-BSD-unspecified |
| notebook | 7.6.5 | no | py123d | BSD-3-Clause |
| notebook-shim | 0.2.4 | no | jupyterlab, notebook | BSD-3-Clause |
| numpy | 1.26.4 | yes | contourpy, embreex, geopandas, imageio, laspy, lord, manifold3d, mapbox-earcut, matplotlib, nuscenes-devkit, opencv-python, opencv-python-headless, pandas, py123d, pycocotools, pycollada, pyogrio, pyquaternion, scikit-learn, scipy, shapely, torchmetrics, torchvision, trimesh, vhacdx, viser, yourdfpy | BSD-3-Clause |
| nvidia-nccl-cu12 | 2.27.5 | no | torch | BSD-3-Clause |
| omegaconf | 2.3.1 | yes | hydra-core, lord, py123d | BSD-3-Clause |
| pandas | 2.3.3 | no | geopandas, py123d | BSD-3-Clause |
| pandocfilters | 1.5.1 | no | nbconvert | BSD-3-Clause |
| parameterized | 0.9.0 | no | nuscenes-devkit | BSD-2-Clause |
| prompt-toolkit | 3.0.53 | no | ipython | LicenseRef-BSD-unspecified |
| protobuf | 7.36.2 | no | google-api-core, googleapis-common-protos, opentelemetry-proto, proto-plus, ray, wandb | BSD-3-Clause |
| psutil | 7.2.2 | no | ipykernel, py123d | BSD-3-Clause |
| pyasn1 | 0.6.5 | no | pyasn1-modules | BSD-2-Clause |
| pyasn1-modules | 0.4.2 | no | google-auth | LicenseRef-BSD-unspecified |
| pycocotools | 2.0.11 | no | nuscenes-devkit | BSD-2-Clause |
| pycollada | 0.9.3 | no | trimesh[easy] | LicenseRef-BSD-unspecified |
| pycparser | 3.11 | no | cffi | BSD-3-Clause |
| pygments | 2.21.0 | no | ipython, nbconvert, pytest, rich | BSD-2-Clause |
| python-json-logger | 4.2.0 | no | jupyter-events | BSD-2-Clause |
| pyzmq | 27.3.0 | no | ipykernel, jupyter-client, jupyter-server | BSD-3-Clause |
| scikit-learn | 1.7.2 | no | nuscenes-devkit | BSD-3-Clause |
| scipy | 1.15.3 | yes | lord, nuscenes-devkit, py123d, scikit-learn, trimesh[easy] | BSD-3-Clause |
| send2trash | 2.2.0 | no | jupyter-server | BSD-3-Clause |
| shapely | 2.0.7 | no | geopandas, nuscenes-devkit, py123d, trimesh[easy] | BSD-3-Clause |
| sympy | 1.14.0 | no | torch | LicenseRef-BSD-unspecified |
| terminado | 0.18.1 | no | jupyter-server, jupyter-server-terminals | BSD-3-Clause |
| threadpoolctl | 3.8.0 | no | scikit-learn | BSD-3-Clause |
| tinycss2 | 1.5.1 | no | bleach[css] | LicenseRef-BSD-unspecified |
| torch | 2.9.1+cu126 | yes | lightning, lord, pytorch-lightning, timm, torchmetrics, torchvision | BSD-3-Clause |
| torchvision | 0.24.1+cu126 | yes | lord, timm | BSD-3-Clause |
| traitlets | 5.16.1 | no | ipykernel, ipython, jupyter-builder, jupyter-client, jupyter-core, jupyter-events, jupyter-server, jupyterlab, matplotlib-inline, nbclient, nbconvert, nbformat | BSD-3-Clause |
| webcolors | 25.10.0 | no | jsonschema[format-nongpl] | BSD-3-Clause |
| webencodings | 0.6.1 | no | bleach, tinycss2 | LicenseRef-BSD-unspecified |
| websockets | 15.0.1 | no | viser | BSD-3-Clause |
| wrapt | 2.5.2 | no | smart-open | BSD-2-Clause |
| xxhash | 4.1.0 | no | trimesh[easy], wandb | BSD-2-Clause |
| zstandard | 0.25.0 | no | viser | BSD-3-Clause |

### D. MIT family (70)

| Package | Version | Direct? | Required by | Licence |
|---|---|---|---|---|
| annotated-types | 0.8.0 | no | pydantic | MIT |
| anyio | 4.16.0 | no | cwevals, httpx, jupyter-server | MIT |
| argon2-cffi | 25.1.0 | no | jupyter-server | MIT |
| argon2-cffi-bindings | 26.2.0 | no | argon2-cffi | MIT |
| async-lru | 2.4.0 | no | jupyterlab | MIT |
| attrs | 26.1.0 | no | aiohttp, jsonschema, referencing | MIT |
| beautifulsoup4 | 4.15.0 | no | nbconvert | MIT |
| cachetools | 7.3.2 | no | nuscenes-devkit, py123d | MIT |
| cffi | 2.1.1 | no | argon2-cffi-bindings, cryptography, pyzmq | MIT-0 |
| charset-normalizer | 3.5.2 | no | requests, trimesh[easy] | MIT |
| colorful | 0.5.8 | no | ray[default] | MIT |
| colorlog | 6.12.0 | no | hydra-colorlog, trimesh[easy] | MIT |
| debugpy | 1.8.22 | no | ipykernel | MIT |
| einops | 0.8.2 | yes | lord | MIT |
| exceptiongroup | 1.3.1 | no | anyio, ipython, pytest | MIT |
| executing | 2.3.0 | no | stack-data | MIT |
| filelock | 4.1.0 | no | huggingface-hub, python-discovery, ray, torch, virtualenv | MIT |
| fonttools | 4.65.0 | no | matplotlib | MIT |
| h11 | 0.16.0 | no | httpcore | MIT |
| hydra-colorlog | 1.2.0 | no | py123d | MIT |
| hydra-core | 1.3.2 | yes | hydra-colorlog, lord, py123d | MIT |
| iniconfig | 2.3.1 | no | pytest | MIT |
| jedi | 0.20.1 | no | ipython | MIT |
| jsonschema | 4.26.0 | no | jupyter-events, jupyterlab-server, nbformat, ray, trimesh[easy] | MIT |
| jsonschema-specifications | 2025.9.1 | no | jsonschema | MIT |
| lark | 1.3.1 | no | rfc3987-syntax | MIT |
| lazrs | 0.8.2 | no | laspy[lazrs] | MIT |
| markdown-it-py | 4.3.0 | no | rich | MIT |
| mdurl | 0.1.2 | no | markdown-it-py | MIT |
| parso | 0.8.7 | no | jedi | MIT |
| pillow | 12.3.0 | yes | imageio, lord, matplotlib, nuscenes-devkit, py123d, torchvision, trimesh[easy] | MIT-CMU |
| platformdirs | 4.12.4 | no | jupyter-core, virtualenv, wandb | MIT |
| pluggy | 1.7.0 | no | pytest | MIT |
| pure-eval | 0.2.4 | no | stack-data | MIT |
| py-spy | 0.4.3 | no | ray[default] | MIT |
| pydantic | 2.14.4 | no | cwevals, ray[default], wandb | MIT |
| pydantic-core | 2.50.5 | no | pydantic | MIT |
| pyogrio | 0.13.0 | no | geopandas, py123d | MIT |
| pyparsing | 3.3.3 | no | matplotlib | MIT |
| pyproj | 3.7.1 | no | geopandas | MIT |
| pyquaternion | 0.9.9 | yes | lord, nuscenes-devkit, py123d | MIT |
| pytest | 9.2.0 | yes | lord[dev] | MIT |
| python-discovery | 1.9.6 | no | virtualenv | MIT |
| pytz | 2026.6 | no | pandas | MIT |
| pywinpty | 3.1.2 | no | jupyter-server, jupyter-server-terminals, terminado | MIT |
| pyyaml | 6.0.3 | no | huggingface-hub, jupyter-events, lightning, omegaconf, pytorch-lightning, ray, timm, wandb | MIT |
| referencing | 0.37.0 | no | jsonschema, jsonschema-specifications, jupyter-events | MIT |
| rfc3339-validator | 0.1.4 | no | jsonschema[format-nongpl], jupyter-events | MIT |
| rfc3986-validator | 0.1.1 | no | jsonschema[format-nongpl], jupyter-events | MIT |
| rfc3987-syntax | 1.1.0 | no | jsonschema[format-nongpl] | MIT |
| rich | 14.3.4 | yes | lord, viser | MIT |
| rpds-py | 0.30.0 | no | jsonschema, referencing | MIT |
| rtree | 1.4.1 | no | trimesh[easy] | MIT |
| six | 1.17.0 | no | opencensus, python-dateutil, rfc3339-validator, yourdfpy | MIT |
| smart-open | 9.0.6 | no | ray[default] | MIT |
| soupsieve | 2.10 | no | beautifulsoup4 | MIT |
| stack-data | 0.6.3 | no | ipython | MIT |
| svg-path | 7.1 | no | trimesh[easy] | MIT |
| termcolor | 3.3.0 | no | fire | MIT |
| tomli | 2.5.0 | no | huggingface-hub, jupyter-builder, jupyterlab, pytest | MIT |
| trimesh | 4.12.2 | no | py123d, viser, yourdfpy | MIT |
| typing-inspection | 0.4.5 | no | pydantic | MIT |
| uri-template | 1.3.0 | no | jsonschema[format-nongpl] | MIT |
| urllib3 | 2.8.0 | no | requests | MIT |
| vhacdx | 0.1.1 | no | trimesh[easy] | MIT |
| virtualenv | 21.15.9 | no | ray[default] | MIT |
| viser | 1.0.24 | no | py123d | MIT |
| wandb | 0.31.0 | yes | lord[wandb] | MIT |
| wcwidth | 0.9.4 | no | prompt-toolkit | MIT |
| yourdfpy | 0.0.60 | no | viser | MIT |

### D. Apache-2.0 (53)

| Package | Version | Direct? | Required by | Licence |
|---|---|---|---|---|
| aiohttp-cors | 0.8.1 | no | ray[default] | Apache-2.0 |
| aiosignal | 1.4.0 | no | aiohttp | Apache-2.0 |
| arrow | 1.4.0 | no | isoduration | Apache-2.0 |
| asttokens | 3.0.2 | no | stack-data | Apache-2.0 |
| async-timeout | 5.0.1 | no | aiohttp | Apache-2.0 |
| bleach | 6.4.0 | no | nbconvert | Apache-2.0 |
| cwevals | 0.0.1b1 | no | wandb | Apache-2.0 |
| distro | 1.9.0 | no | cwevals | Apache-2.0 |
| dracopy | 2.2.0 | no | py123d | Apache-2.0 |
| fire | 0.7.1 | no | nuscenes-devkit | Apache-2.0 |
| frozenlist | 1.8.0 | no | aiohttp, aiosignal | Apache-2.0 |
| google-api-core | 2.44.0 | no | opencensus | Apache-2.0 |
| google-auth | 2.62.2 | no | google-api-core | Apache-2.0 |
| googleapis-common-protos | 1.76.0 | no | google-api-core, opentelemetry-exporter-otlp-proto-http | Apache-2.0 |
| grpcio | 1.85.3 | no | ray[default] | Apache-2.0 |
| hf-xet | 1.8.0 | no | huggingface-hub | Apache-2.0 |
| huggingface-hub | 1.33.0 | yes | lord, timm | Apache-2.0 |
| json5 | 0.17.3 | no | jupyterlab-server | Apache-2.0 |
| lightning | 2.6.6 | yes | lord | Apache-2.0 |
| lightning-utilities | 0.15.3 | no | lightning, pytorch-lightning, torchmetrics | Apache-2.0 |
| manifold3d | 3.5.5 | no | trimesh[easy] | Apache-2.0 |
| msgpack | 1.2.4 | no | ray | Apache-2.0 |
| multidict | 7.1.0 | no | aiohttp, yarl | Apache-2.0 |
| nuscenes-devkit | 1.2.0 | yes | lord | Apache-2.0 |
| nvidia-nvtx-cu12 | 12.6.77 | no | torch | Apache-2.0 |
| opencensus | 0.11.4 | no | ray[default] | Apache-2.0 |
| opencensus-context | 0.1.3 | no | opencensus | Apache-2.0 |
| opencv-python | 4.11.0.86 | no | py123d | Apache-2.0 |
| opencv-python-headless | 4.11.0.86 | yes | lord, nuscenes-devkit | Apache-2.0 |
| opentelemetry-api | 1.45.2 | no | google-api-core, opentelemetry-exporter-http-transport, opentelemetry-exporter-otlp-proto-http, opentelemetry-exporter-prometheus, opentelemetry-sdk, opentelemetry-semantic-conventions, wandb | Apache-2.0 |
| opentelemetry-exporter-http-transport | 0.66b2 | no | opentelemetry-exporter-otlp-proto-http | Apache-2.0 |
| opentelemetry-exporter-otlp-common | 0.66b2 | no | opentelemetry-exporter-otlp-proto-http | Apache-2.0 |
| opentelemetry-exporter-otlp-proto-common | 1.45.2 | no | opentelemetry-exporter-otlp-proto-http | Apache-2.0 |
| opentelemetry-exporter-otlp-proto-http | 1.45.2 | no | wandb | Apache-2.0 |
| opentelemetry-exporter-prometheus | 0.66b2 | no | ray[default] | Apache-2.0 |
| opentelemetry-proto | 1.45.2 | no | opentelemetry-exporter-otlp-proto-common, opentelemetry-exporter-otlp-proto-http, ray[default] | Apache-2.0 |
| opentelemetry-sdk | 1.45.2 | no | opentelemetry-exporter-otlp-common, opentelemetry-exporter-otlp-proto-http, opentelemetry-exporter-prometheus, ray[default], wandb | Apache-2.0 |
| opentelemetry-semantic-conventions | 0.66b2 | no | opentelemetry-sdk | Apache-2.0 |
| overrides | 7.7.0 | no | jupyter-server | Apache-2.0 |
| propcache | 0.5.4 | no | aiohttp, yarl | Apache-2.0 |
| proto-plus | 1.29.0 | no | google-api-core | Apache-2.0 |
| py123d | 0.5.1 | yes | lord | Apache-2.0 |
| pyarrow | 25.0.1 | no | py123d | Apache-2.0 |
| pytorch-lightning | 2.6.6 | no | lightning | Apache-2.0 |
| ray | 2.60.0 | no | py123d | Apache-2.0 |
| requests | 2.34.2 | no | google-api-core, jupyterlab-server, opentelemetry-exporter-http-transport[requests], opentelemetry-exporter-otlp-proto-http, py123d, ray, ray[default], viser, wandb | Apache-2.0 |
| safetensors | 0.8.0 | yes | lord, timm | Apache-2.0 |
| timm | 1.0.31 | yes | lord | Apache-2.0 |
| torchmetrics | 1.9.0 | yes | lightning, lord, pytorch-lightning | Apache-2.0 |
| tornado | 6.5.10 | no | ipykernel, jupyter-client, jupyter-server, jupyterlab, notebook, terminado | Apache-2.0 |
| tzdata | 2026.6 | no | arrow, pandas, python-dateutil | Apache-2.0 |
| websocket-client | 1.9.2 | no | jupyter-server | Apache-2.0 |
| yarl | 1.25.1 | no | aiohttp | Apache-2.0 |

### D. NVIDIA proprietary (CUDA EULA / SLA) (14)

| Package | Version | Direct? | Required by | Licence |
|---|---|---|---|---|
| nvidia-cublas-cu12 | 12.6.4.1 | no | nvidia-cudnn-cu12, nvidia-cusolver-cu12, torch | LicenseRef-NVIDIA-CUDA-EULA |
| nvidia-cuda-cupti-cu12 | 12.6.80 | no | torch | LicenseRef-NVIDIA-CUDA-EULA |
| nvidia-cuda-nvrtc-cu12 | 12.6.77 | no | torch | LicenseRef-NVIDIA-CUDA-EULA |
| nvidia-cuda-runtime-cu12 | 12.6.77 | no | torch | LicenseRef-NVIDIA-CUDA-EULA |
| nvidia-cudnn-cu12 | 9.10.2.21 | no | torch | LicenseRef-NVIDIA-CUDA-EULA |
| nvidia-cufft-cu12 | 11.3.0.4 | no | torch | LicenseRef-NVIDIA-CUDA-EULA |
| nvidia-cufile-cu12 | 1.11.1.6 | no | torch | LicenseRef-NVIDIA-CUDA-EULA |
| nvidia-curand-cu12 | 10.3.7.77 | no | torch | LicenseRef-NVIDIA-CUDA-EULA |
| nvidia-cusolver-cu12 | 11.7.1.2 | no | torch | LicenseRef-NVIDIA-CUDA-EULA |
| nvidia-cusparse-cu12 | 12.5.4.2 | no | nvidia-cusolver-cu12, torch | LicenseRef-NVIDIA-CUDA-EULA |
| nvidia-cusparselt-cu12 | 0.7.1 | no | torch | LicenseRef-NVIDIA-CUDA-EULA |
| nvidia-nvjitlink-cu12 | 12.6.85 | no | nvidia-cufft-cu12, nvidia-cusolver-cu12, nvidia-cusparse-cu12, torch | LicenseRef-NVIDIA-CUDA-EULA |
| nvidia-nvshmem-cu12 | 3.3.20 | no | torch | LicenseRef-NVIDIA-CUDA-EULA |
| triton | 3.5.1 | no | torch | MIT AND LicenseRef-NVIDIA-CUDA-EULA |

### D. Other permissive (ISC, PSF, Matplotlib) (9)

| Package | Version | Direct? | Required by | Licence |
|---|---|---|---|---|
| aiohappyeyeballs | 2.7.1 | no | aiohttp | PSF-2.0 |
| defusedxml | 0.7.1 | no | nbconvert | PSF-2.0 |
| distlib | 0.4.4 | no | virtualenv | PSF-2.0 |
| isoduration | 20.11.0 | no | jsonschema[format-nongpl] | ISC |
| mapbox-earcut | 2.1.0 | no | py123d, trimesh[easy] | ISC |
| matplotlib | 3.10.9 | no | descartes, nuscenes-devkit, py123d | LicenseRef-Matplotlib |
| pexpect | 4.9.0 | no | ipython | ISC |
| ptyprocess | 0.7.0 | no | pexpect, terminado | ISC |
| typing-extensions | 4.16.0 | no | aiohttp, aiosignal, anyio, async-lru, beautifulsoup4, cryptography, cwevals, exceptiongroup, grpcio, huggingface-hub, ipython, jupyter-client, jupyterlab, lightning, lightning-utilities, mistune, multidict, opentelemetry-api, opentelemetry-exporter-otlp-proto-http, opentelemetry-sdk, opentelemetry-semantic-conventions, py123d, pydantic, pydantic-core, pytorch-lightning, referencing, torch, typing-inspection, virtualenv, viser, wandb | PSF-2.0 |

### D. Dual / combined permissive (7)

| Package | Version | Direct? | Required by | Licence |
|---|---|---|---|---|
| aiohttp | 3.14.5 | no | aiohttp-cors, fsspec[http], ray[default] | Apache-2.0 AND MIT |
| cryptography | 50.0.2 | no | google-auth | Apache-2.0 OR BSD-3-Clause |
| jupyter-builder | 1.3.0 | no | jupyterlab, notebook | Apache-2.0 AND BSD-2-Clause AND BSD-3-Clause AND ISC AND MIT |
| packaging | 26.3 | no | geopandas, huggingface-hub, hydra-core, ipykernel, jupyter-events, jupyter-server, jupyterlab, jupyterlab-server, lightning, lightning-utilities, matplotlib, nbconvert, pyogrio, pytest, pytorch-lightning, ray, torchmetrics, virtualenv, wandb | Apache-2.0 OR BSD-2-Clause |
| prometheus-client | 0.26.0 | no | jupyter-server, opentelemetry-exporter-prometheus, ray[default] | Apache-2.0 AND BSD-2-Clause |
| python-dateutil | 3.0.0 | no | arrow, jupyter-client, matplotlib, pandas, pycollada | Apache-2.0 OR BSD-3-Clause |
| sniffio | 1.3.1 | no | cwevals | MIT OR Apache-2.0 |

### D. Weak copyleft (MPL-2.0) (3)

| Package | Version | Direct? | Required by | Licence |
|---|---|---|---|---|
| certifi | 2026.10.23 | no | httpcore, httpx, pyogrio, pyproj, requests | MPL-2.0 |
| fqdn | 1.6.0 | no | jsonschema[format-nongpl] | MPL-2.0 |
| tqdm | 4.70.1 | yes | huggingface-hub, lightning, lord, nuscenes-devkit, py123d, pytorch-lightning, viser | MPL-2.0 AND MIT |

## E. Native libraries bundled inside Python wheels

Licences as reported by the wheel's own notices. Blank means the wheel does not state one.

| Library | Inside wheel | Licence |
|---|---|---|
| OpenBLAS | numpy 1.26.4 | BSD-3-Clause |
| libgfortran / libquadmath | numpy 1.26.4 | GPL-3.0-or-later WITH GCC-exception-3.1 |
| FFmpeg | opencv-python-headless 4.11.0.86 | LGPL-2.1-or-later |
| OpenSSL 1.1 | opencv-python-headless 4.11.0.86 | OpenSSL |
| OpenBLAS | opencv-python-headless 4.11.0.86 | BSD-3-Clause |
| libgfortran | opencv-python-headless 4.11.0.86 | GPL-3.0-or-later WITH GCC-exception-3.1 |
| libvpx | opencv-python-headless 4.11.0.86 | BSD-3-Clause |
| libpng | opencv-python-headless 4.11.0.86 | Libpng |
| libjpeg | pillow 12.3.0 | - |
| libpng | pillow 12.3.0 | - |
| libtiff | pillow 12.3.0 | - |
| libwebp | pillow 12.3.0 | - |
| freetype | pillow 12.3.0 | FTL |
| harfbuzz | pillow 12.3.0 | - |
| lcms2 | pillow 12.3.0 | - |
| openjpeg | pillow 12.3.0 | - |
| libavif | pillow 12.3.0 | - |
| zstd | pillow 12.3.0 | - |
| liblzma | pillow 12.3.0 | - |
| OpenBLAS | scipy 1.15.3 | BSD-3-Clause |
| libgfortran / libquadmath | scipy 1.15.3 | GPL-3.0-or-later WITH GCC-exception-3.1 |
| bundled libraries (see the notices inside the wheel) | torch 2.9.1+cu126 | - |
| FFmpeg | opencv-python 4.11.0.86 | LGPL-2.1-or-later |
| Qt 5.15 | opencv-python 4.11.0.86 | LGPL-3.0-only |
| OpenSSL 1.1 | opencv-python 4.11.0.86 | OpenSSL |
| OpenBLAS | opencv-python 4.11.0.86 | BSD-3-Clause |
| libgfortran | opencv-python 4.11.0.86 | GPL-3.0-or-later WITH GCC-exception-3.1 |
| libvpx | opencv-python 4.11.0.86 | BSD-3-Clause |
| libpng | opencv-python 4.11.0.86 | Libpng |
| GDAL and its dependencies | pyogrio 0.13.0 | MIT and others, statically linked |
| GEOS | shapely 2.0.7 | LGPL-2.1-or-later |
| NVIDIA ptxas / cuobjdump / nvdisasm / CUPTI / libdevice | triton 3.5.1 | LicenseRef-NVIDIA-CUDA-EULA |
| LLVM | triton 3.5.1 | Apache-2.0 WITH LLVM-exception |
| Intel Embree 4 | embreex 4.4.0.post1 | Apache-2.0 |
| oneTBB | embreex 4.4.0.post1 | Apache-2.0 |
| PROJ | pyproj 3.7.1 | MIT |
| libcurl | pyproj 3.7.1 | curl |
| SQLite | pyproj 3.7.1 | blessing |
| libtiff | pyproj 3.7.1 | libtiff |
| libspatialindex | rtree 1.4.1 | MIT |

LGPL and GPL-with-exception libraries (FFmpeg, Qt, GEOS, libgfortran) matter only if you redistribute the wheels (for example in a container image): ship the wheel's own notices and keep the libraries replaceable.

## F. Datasets

| Dataset | Licence | Used for / where |
|---|---|---|
| nuScenes | CC-BY-NC-SA-4.0 AND LicenseRef-nuScenes-Terms | planning/nav123d/config/test_scene_filter/lord_nuscenes_val.yaml (834 scene ids); planning/alpasim/rigs/rig/nuscenes*.yaml |
| nuPlan / OpenScene v1.1 (NAVSIM navtrain, navtest) | CC-BY-NC-SA-4.0 AND LicenseRef-nuPlan-Terms | configs/planning/*; planning/navsim/rows/*.sh |
| Argoverse 2 Sensor | CC-BY-NC-SA-4.0 | planning/nav123d/config/test_scene_filter/lord_av2-sensor_val.yaml (663 scene ids) |
| Waymo Open Dataset (perception) | LicenseRef-Waymo-Dataset-License | assets/visibility/wod.npz (202 log names + BEV masks); planning/nav123d/config/test_scene_filter/lord_wod-perception_val.yaml (1058 scene ids); planning/alpasim/rigs/rig/waymo*.yaml |
| KITTI-360 | CC-BY-NC-SA-3.0 | assets/visibility/kitti360.npz (9 log names + masks); planning/alpasim/rigs/rig/kitti360*.yaml |
| PandaSet | CC-BY-4.0 | planning/alpasim/rigs/rig/pandaset*.yaml |
| NVIDIA PhysicalAI-Autonomous-Vehicles (NCore) | LicenseRef-NVIDIA-AV-Dataset-License | configs/seg/eval/ncore.yaml; patches/py123d_a63e5a2.patch |
| PCCR (Plentiful CARLA Camera Rigs) | CC-BY-NC-4.0 | lord/datasets/pccr_*.py; planning/alpasim/rigs/rig/pccr_*.yaml (calibration-derived) |
| AlpaSim Challenge 2026 nuPlan track | CC-BY-NC-SA-4.0 | ALPASIM_NUPLAN_ROOT (not committed) |

## G. Model weights

| Weights | Kind | Version | Licence | Notes |
|---|---|---|---|---|
| DINOv2 ViT-S/14, ViT-B/14, ViT-L/14 (LVD-142M) | third-party weights | LVD142M | Apache-2.0 |   |
| kyutai/ovie-512 | third-party weights | Hub revision d4a20a7 | MIT | Pinned in lord/nvs/ovie.py. |
| GTRS-Dense checkpoint, trajectory vocabulary, navtrain PDM scores, DD3D V2-99 backbone | third-party weights | as released by NVlabs/GTRS | LicenseRef-Unknown | Licence of these assets not established. |
| lord-seg | LoRD weights | release | CC-BY-NC-SA-4.0 | Trained on nuScenes. Non-commercial. |
| lord-planning | LoRD weights | release | CC-BY-NC-SA-4.0 | Trained on nuPlan / OpenScene. Non-commercial. |
| lord-det | LoRD weights | release | CC-BY-NC-4.0 | Trained on PCCR. Non-commercial. |

#!/bin/bash
# light_env <directory>: a python environment for fits and flow training on a compute node's own disk, in a few minutes.
# Sourced by jobs on clusters whose nodes reach the internet (CSAIL, Engaging). Sets LIGHT_PY; needs REPO.
#
# Forward networks and flows need no Drake (benchmarks do: those use the images); JAX is here only because every robot
# of the project registers at import. Everything is pinned: uv by its sha256, every package by the images' own
# constraints, jrl by commit, ikflow from the staged tree. The environment is throwaway: one per job, in a private
# directory on the node, deleted with it. Never one per array task.
LIGHT_UV=https://github.com/astral-sh/uv/releases/download/0.13.6/uv-x86_64-unknown-linux-gnu.tar.gz
LIGHT_UV_SHA=f29c3e94ffabd7e6f3ba521dba169a9b7ec12100bf3257087f0f24f6123f3645        # as published, 2026-12-27
LIGHT_JRL=5032d22db0608d36729c41d974d6bc8f9c5b41cf                                    # as in both images

light_env() {
    local d="$1" add try
    mkdir -p "$d/bin"
    curl -sSfL --retry 5 --max-time 300 -o "$d/uv.tar.gz" "$LIGHT_UV" || { echo "light_env: cannot fetch uv" >&2; return 1; }
    echo "$LIGHT_UV_SHA  $d/uv.tar.gz" | sha256sum -c --quiet - || { echo "STOP: uv is not the pinned one -- tell Thomas" >&2; return 1; }
    tar -xzf "$d/uv.tar.gz" -C "$d/bin" --strip-components=1 || return 1
    export UV_CACHE_DIR="$d/cache" UV_PYTHON_INSTALL_DIR="$d/python" PYTHONNOUSERSITE=1
    "$d/bin/uv" venv --quiet --python 3.12 "$d/venv" || return 1
    LIGHT_PY="$d/venv/bin/python"
    add=("$d/bin/uv" pip install --quiet --python "$LIGHT_PY" -c "$REPO/cluster/engaging/constraints.txt")
    ## Exact pins everywhere, so searching both indexes cannot pick a stray package.
    for try in 1 2 3; do
        "${add[@]}" --extra-index-url https://download.pytorch.org/whl/cu126 --index-strategy unsafe-best-match \
            torch==2.14.0+cu126 setuptools==78.1.0 numpy==2.5.2 klampt==0.10.1.post1 more-itertools==11.1.0 tqdm==4.70.0 \
            pyyaml==6.0.3 matplotlib==3.11.1 meshcat==0.3.2 pyopengl==3.1.10 nvidia-ml-py roma==1.6.1 FrEIA==0.2 pytorch-lightning==2.6.5 wandb==0.29.0 \
            "jax[cpu]==0.11.2" soromox==0.5.0 optimistix==0.1.0 equinox==0.13.8 diffrax==0.7.2 lineax==0.1.1 \
            && "${add[@]}" --no-deps "jrl @ git+https://github.com/jstmn/Jrl.git@$LIGHT_JRL" && break
        [ "$try" -lt 3 ] || { echo "light_env: the installs failed three times" >&2; return 1; }
        sleep 20
    done
    ## ikflow imports klampt's viewer, which wants a GL library at import, though training never draws anything. A node that has
    ## none gets an empty stand-in, in this throwaway environment only.
    "$LIGHT_PY" -c "from OpenGL import GL" 2>/dev/null || {
        echo "light_env: no GL library on $(hostname); klampt's viewer gets a stand-in"
        "$LIGHT_PY" - <<'PY' || return 1
import importlib.util, os
vis = os.path.join(os.path.dirname(importlib.util.find_spec("klampt").origin), "vis", "__init__.py")
with open(vis, "w") as f:
    f.write("def __getattr__(name):\n    raise AttributeError('klampt.vis is a stand-in here: no GL library')\n")
PY
    }
    export PYTHONPATH="$REPO/third_party/ikflow"
    (cd "$REPO" && "$LIGHT_PY" - <<'PY'
import sys
sys.path.insert(0, ".")
import torch, pytorch_lightning, FrEIA, klampt, jrl.robots, ikflow.ikflow_solver
import src.register_robots, src.marker_fk.register, scripts.marker_fk.build_flow_dataset, scripts.marker_fk.fit
assert torch.__version__ == "2.14.0+cu126", torch.__version__
print("light environment ready: torch", torch.__version__)        # the GPU is the caller's check: a fault there is the node's
PY
    ) || { echo "light_env: an import failed" >&2; return 1; }
}

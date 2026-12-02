#!/bin/bash
# GEAR-SONIC deployment on the lab PC cral02, ONLY in Docker, ONLY on GPU 0. Nothing is installed on the host.
#
# Uses NVIDIA's own Dockerfile (gear_sonic_deploy/docker/Dockerfile.ros2) UNCHANGED, but NOT their launcher
# (run-ros2-dev.sh), because that launcher:
#   - gives the container ALL GPUs (--gpus all); GPU 1 on cral02 belongs to other users;
#   - force-removes any container named g1-deploy-dev / g1-ros2-dev / g1-jetson-dev on the machine;
#   - builds on CUDA 12.4.1, which (as far as we know) predates Blackwell (RTX PRO 6000) support; we build on CUDA 12.8.1.
#
#   ./sonic_cral02.sh check                      # read-only: GPU, docker, ports, TensorRT, models (run this first)
#   ./sonic_cral02.sh extract-trt <TensorRT.tar.gz>   # unpack TensorRT 10.13 into the PROJECT folder (no host install)
#   ./sonic_cral02.sh build                      # docker build (image xfeas-sonic-deploy:cu128); ~20-40 min, ~15 GB
#   ./sonic_cral02.sh shell                      # interactive container: then `source scripts/setup_env.sh && just build`
#   ./sonic_cral02.sh gpu-test                   # one-off: what GPUs does the container see? (must be ONLY GPU 0)
#
# Everything the container writes goes to the mounted project folders (build/ and logs/ inside gear_sonic_deploy).
set -euo pipefail

ROOT="$(cd "$(dirname "$(readlink -f "$0")")/../.." && pwd)"     # the BOLT repo
BASE=${BOLT_BASELINES:-$ROOT/third_party}                       # released controllers (third_party/setup.sh)
REPO=$BASE/GR00T-WholeBodyControl
DEPLOY=$REPO/gear_sonic_deploy
MODELS=$BASE/GEAR-SONIC                       # the exact ONNX files every simulator run / training used
TRT_DIR=${TRT_DIR:-$BASE/tensorrt}            # TensorRT 10.13 (x86_64, CUDA 12.x) unpacked here
CUDA_VERSION=${CUDA_VERSION:-12.9.1}                   # matches TensorRT-10.13.0.35 ...cuda-12.9; Blackwell-capable
CTX=$ROOT/real_robot/docker/sonic_ctx              # our build context (see prep-ctx)
ORT_URL=https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/1.16.3/microsoft.ml.onnxruntime.1.16.3.nupkg
IMAGE=${IMAGE:-xfeas-sonic-deploy:cu${CUDA_VERSION//./}}
NAME=xfeas-sonic-$USER
GPU=${GPU:-0}                                          # cral02: always 0 (GPU 1 belongs to others). cral01: set GPU= after checking nvidia-smi
IMG_TAR=${SONIC_IMAGE_TAR:-$BASE/docker_images/xfeas-sonic-deploy_cu1291.tar.gz}   # image exported from cral02 (load-image)

trt_root() { { ls -d "$TRT_DIR"/TensorRT-10.13* 2>/dev/null || true; } | sort -V | tail -1; }

cmd=${1:-help}; shift || true
case "$cmd" in
check)
    echo "== host (read-only checks)"
    uname -m; nvidia-smi --query-gpu=index,name,driver_version,memory.used --format=csv
    docker info 2>/dev/null | grep -E "Runtimes|Server Version"
    ss -ltn 2>/dev/null | grep -E ":(5556|5557)\b" && echo "WARNING: ZMQ ports 5556/5557 already in use" || echo "ports 5556/5557 free"
    docker ps -a --format '{{.Names}}' | grep -x "$NAME" && echo "container $NAME exists (stopped or running)" || echo "no container named $NAME"
    T=$(trt_root); [[ -n "$T" ]] && echo "TensorRT: $T" || echo "TensorRT 10.13 NOT found in $TRT_DIR (run extract-trt)"
    for f in model_encoder.onnx model_decoder.onnx planner_sonic.onnx observation_config.yaml; do
        [[ -f "$MODELS/$f" ]] && echo "model ok: $f" || echo "MISSING model: $MODELS/$f"; done
    docker image inspect "$IMAGE" >/dev/null 2>&1 && echo "image $IMAGE built" || echo "image $IMAGE not built yet"
    ;;
extract-trt)
    TAR=${1:?"usage: extract-trt <TensorRT-10.13*.tar.gz>"}
    [[ "$(basename "$TAR")" == TensorRT-10.13* ]] || { echo "expected a TensorRT-10.13* tar (NVIDIA requires exactly 10.13 on x86_64)"; exit 1; }
    mkdir -p "$TRT_DIR"; echo "unpacking into $TRT_DIR (project folder; nothing on the host system)"
    tar -xzf "$TAR" -C "$TRT_DIR"; echo "TensorRT: $(trt_root)"; ls "$(trt_root)/lib" | grep -E "libnvinfer.so.10" | head -2
    ;;
load-image)
    # on another machine (e.g. cral01): load the image built on cral02 instead of rebuilding (~10 min)
    [[ -f "$IMG_TAR" ]] || { echo "missing $IMG_TAR"; exit 1; }
    ( cd "$(dirname "$IMG_TAR")" && sha256sum -c "$(basename "$IMG_TAR").sha256" ) || { echo "checksum FAILED"; exit 1; }
    gunzip -c "$IMG_TAR" | docker load
    ;;
prep-ctx)
    # 2026-11-19: NVIDIA's install_deps.sh downloads ONNX Runtime 1.16.3 from github.com/microsoft/onnxruntime, which now
    # returns 404. Same version, official Microsoft NuGet package (libonnxruntime.so + C/C++ headers), placed where
    # install_deps.sh looks first (/opt/onnxruntime: it skips its own download when that directory exists).
    # NVIDIA's files are NOT edited: the two install scripts are copied unchanged; Dockerfile.sonic = Dockerfile.ros2 + 1 step.
    rm -rf "$CTX"; mkdir -p "$CTX/scripts" "$CTX/onnxruntime/include" "$CTX/onnxruntime/lib"
    cp "$DEPLOY/scripts/install_deps.sh" "$DEPLOY/scripts/install_ros2_humble.sh" "$CTX/scripts/"
    T=$(mktemp -d); curl -sSfL -o "$T/ort.nupkg" "$ORT_URL"
    python3 - "$T/ort.nupkg" "$CTX/onnxruntime" <<'PY'
import sys, zipfile, os, shutil
z = zipfile.ZipFile(sys.argv[1]); out = sys.argv[2]
for n in z.namelist():
    if n.startswith("build/native/include/") and n.endswith(".h"):
        with z.open(n) as s, open(os.path.join(out, "include", os.path.basename(n)), "wb") as d: shutil.copyfileobj(s, d)
with z.open("runtimes/linux-x64/native/libonnxruntime.so") as s, open(os.path.join(out, "lib", "libonnxruntime.so.1.16.3"), "wb") as d:
    shutil.copyfileobj(s, d)
print("onnxruntime 1.16.3 from NuGet:", sorted(os.listdir(os.path.join(out, "include")))[:4], "...")
PY
    rm -rf "$T"
    ( cd "$CTX/onnxruntime/lib" && ln -sf libonnxruntime.so.1.16.3 libonnxruntime.so.1 && ln -sf libonnxruntime.so.1 libonnxruntime.so )
    awk '/^COPY scripts\/install_deps.sh/ && !done {
            print "# xfeas (cral02): ONNX Runtime 1.16.3 from Microsoft NuGet (GitHub release URL in install_deps.sh is 404)";
            print "COPY onnxruntime /opt/onnxruntime";
            print "RUN echo /opt/onnxruntime/lib > /etc/ld.so.conf.d/onnxruntime.conf && ln -sf /opt/onnxruntime/lib/libonnxruntime.so /usr/local/lib/ && ln -sf /opt/onnxruntime/include /usr/local/include/onnxruntime && ldconfig";
            done=1 }
         { print }' "$DEPLOY/docker/Dockerfile.ros2" > "$CTX/Dockerfile.sonic"
    diff "$DEPLOY/docker/Dockerfile.ros2" "$CTX/Dockerfile.sonic" || true
    ls -la "$CTX/onnxruntime/lib"
    ;;
build)
    [[ -f "$CTX/Dockerfile.sonic" ]] || { echo "run prep-ctx first"; exit 1; }
    echo "building $IMAGE: NVIDIA Dockerfile.ros2 + ONNX Runtime step, base nvidia/cuda:${CUDA_VERSION}-devel-ubuntu22.04"
    docker build --network host -f "$CTX/Dockerfile.sonic" -t "$IMAGE" \
        --build-arg CUDA_VERSION="$CUDA_VERSION" --build-arg CUDA_BASE_IMAGE=nvidia/cuda "$CTX"
    ;;
gpu-test)
    docker run --rm --gpus "\"device=$GPU\"" -e NVIDIA_VISIBLE_DEVICES=$GPU "$IMAGE" nvidia-smi -L
    ;;
stage-ws)
    # 2026-11-19: Docker (root) cannot bind-mount /p/cral (NFS, root squash) -> the container works in Docker named
    # volumes, filled by streaming tar from this user's side. Workspace = the COMMITTED files of gear_sonic_deploy (our
    # clone is a sparse checkout; git archive gives every tracked file), git-lfs pointers replaced from the local LFS
    # cache, plus the release ONNX models (baselines/GEAR-SONIC, the files all training used) at the documented paths.
    ST=$(mktemp -d /tmp/claude-15744551/xfeas_ws.XXXX 2>/dev/null || mktemp -d); trap 'rm -rf "$ST"' EXIT
    ( cd "$REPO" && GIT_LFS_SKIP_SMUDGE=1 git archive HEAD gear_sonic_deploy | tar -x -C "$ST" )
    python3 - "$REPO" "$ST" <<'PY'
import os, sys, shutil
repo, st = sys.argv[1:]
miss = []; fixed = 0
for root, _, files in os.walk(os.path.join(st, "gear_sonic_deploy")):
    for f in files:
        p = os.path.join(root, f)
        if os.path.getsize(p) > 300: continue
        txt = open(p, "rb").read()
        if not txt.startswith(b"version https://git-lfs.github.com/spec/v1"): continue
        oid = [l.split()[1].split(":")[1] for l in txt.decode().splitlines() if l.startswith("oid ")][0]
        src = os.path.join(repo, ".git", "lfs", "objects", oid[:2], oid[2:4], oid)
        if os.path.exists(src): shutil.copyfile(src, p); fixed += 1
        else: miss.append(os.path.relpath(p, st))
print(f"[stage-ws] git-lfs files filled from cache: {fixed}; still pointers: {len(miss)}")
for m in miss: print("   MISSING", m)
PY
    D="$ST/gear_sonic_deploy"; mkdir -p "$D/policy/release" "$D/planner/target_vel/V2"
    cp "$MODELS/model_encoder.onnx" "$MODELS/model_decoder.onnx" "$D/policy/release/"
    cp "$MODELS/planner_sonic.onnx" "$D/planner/target_vel/V2/"
    cp -r "$ROOT/real_robot" "$ST/real_robot" 2>/dev/null || true; rm -rf "$ST/real_robot/samples" "$ST/real_robot/docker/sonic_ctx"
    docker volume create xfeas-sonic-ws >/dev/null
    tar -C "$ST" -cf - gear_sonic_deploy real_robot | docker run -i --rm -v xfeas-sonic-ws:/workspace "$IMAGE" \
        bash -c "set -e; mkdir -p /workspace/g1_deploy /workspace/.trt_keep
                 (cd /workspace/g1_deploy && find . -name '*.trt' -exec cp --parents {} /workspace/.trt_keep/ \; ) || true
                 rm -rf /workspace/g1_deploy/* /workspace/real_robot && tar -xf - -C /tmp
                 cp -a /tmp/gear_sonic_deploy/. /workspace/g1_deploy/ && cp -a /tmp/real_robot /workspace/real_robot
                 cp -a /workspace/.trt_keep/. /workspace/g1_deploy/ 2>/dev/null || true
                 python3 /workspace/real_robot/docker/patches/estop_patch.py /workspace/g1_deploy/src/g1/g1_deploy_onnx_ref/src/g1_deploy_onnx_ref.cpp
                 echo 'NOTE: run   ./sonic_cral02.sh run \"source scripts/setup_env.sh; export HAS_ROS2=0; just build\"   to recompile'
                 du -sh /workspace/g1_deploy; find /workspace/g1_deploy -name '*.trt' | wc -l"
    ;;
stage-trt)
    T=$(trt_root); [[ -n "$T" ]] || { echo "TensorRT 10.13 not found"; exit 1; }
    docker volume create xfeas-trt >/dev/null
    tar -C "$T" --exclude="*.a" -chf - include lib bin | docker run -i --rm -v xfeas-trt:/opt/TensorRT "$IMAGE" \
        bash -c "tar -xf - -C /opt/TensorRT && ls /opt/TensorRT/lib | grep -E '^libnvinfer.so.10' && du -sh /opt/TensorRT"
    ;;
shell|run)
    docker image inspect "$IMAGE" >/dev/null 2>&1 || { echo "image $IMAGE not built - run build first"; exit 1; }
    for v in xfeas-sonic-ws xfeas-trt; do docker volume inspect $v >/dev/null 2>&1 || { echo "volume $v missing - run stage-ws / stage-trt"; exit 1; }; done
    N=$NAME; [[ "$cmd" == run ]] && N=$NAME-run
    docker ps -a --format '{{.Names}}' | grep -qx "$N" && { echo "container $N already exists - 'docker rm $N' if it is yours and stopped"; exit 1; }
    TTY=(); [[ "$cmd" == shell ]] && TTY=(-it)
    CMDL=(bash); [[ "$cmd" == run ]] && CMDL=(bash -c "$*")
    docker run "${TTY[@]}" --rm --name "$N" \
        --network host --ipc host \
        --gpus "\"device=$GPU\"" -e NVIDIA_VISIBLE_DEVICES=$GPU -e CUDA_VISIBLE_DEVICES=0 \
        -v xfeas-sonic-ws:/workspace -v xfeas-trt:/opt/TensorRT:ro \
        -e ROS_DOMAIN_ID=77 -e ROS_LOCALHOST_ONLY=1 -e HAS_ROS2=0 \
        -w /workspace/g1_deploy "$IMAGE" "${CMDL[@]}"
    ;;
export-logs)
    # copy logs written inside the volume back to the project folder (this user's side, no root writes on NFS)
    OUT=$ROOT/real_robot/logs_robot/$(date +%m%d_%H%M); mkdir -p "$OUT"
    docker run --rm -v xfeas-sonic-ws:/workspace "$IMAGE" bash -c "cd /workspace && tar -cf - g1_deploy/logs real_robot/logs 2>/dev/null" | tar -xf - -C "$OUT"
    echo "logs -> $OUT"
    ;;
*)
    sed -n 2,16p "$0"
    ;;
esac

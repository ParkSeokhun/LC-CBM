#!/bin/bash
# usage: [GPU=1] [INTERV_ARGS='...'] ./run.sh <tag> <train.py args...>
# train (resumable; skipped if results/<tag>.json exists) -> interventions -> concept calibration.
cd "$(dirname "$0")"; mkdir -p results/ckpt results/interv results/calib logs
export CUDA_VISIBLE_DEVICES=${GPU:-0}
PY=${PY:-python}
tag=$1; shift
[ -f results/$tag.json ] || $PY src/train.py --tag $tag "$@" || exit 1
$PY -c "import json,sys; sys.exit(0 if json.load(open('results/interv/$tag.json')).get('done') else 1)" 2>/dev/null \
  || $PY src/intervene.py --tag $tag ${INTERV_ARGS} >> logs/$tag.interv 2>&1 || exit 1
[ -f results/calib/$tag.json ] || (cd src && $PY eval_calib.py $tag >> ../logs/$tag.calib 2>&1)

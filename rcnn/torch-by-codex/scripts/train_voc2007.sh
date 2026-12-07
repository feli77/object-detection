#!/usr/bin/env bash
set -euo pipefail

VOC_ROOT="${VOC_ROOT:-data/VOCdevkit/VOC2007}"
RUN_DIR="${RUN_DIR:-work/voc2007-paper}"
ASSETS="${ASSETS:-data/rcnn}"
DEVICE="${DEVICE:-auto}"
BATCH_SIZE="${BATCH_SIZE:-128}"

python scripts/convert_caffenet.py \
  --caffemodel "$ASSETS/caffe_nets/ilsvrc_2012_train_iter_310k" \
  --prototxt "$ASSETS/caffenet_deploy.prototxt" --mean "$ASSETS/mean/ilsvrc_2012_mean.npy" \
  --output "$ASSETS/initialization.pt"
python scripts/import_selective_search.py --voc-root "$VOC_ROOT" --split trainval \
  --mat "$ASSETS/selective_search_boxes/voc_2007_trainval.mat" --output "$RUN_DIR/proposals_trainval"
python -m rcnn finetune --voc-root "$VOC_ROOT" --split trainval \
  --proposals "$RUN_DIR/proposals_trainval" --output "$RUN_DIR/cnn.pt" \
  --device "$DEVICE" --batch-size "$BATCH_SIZE" --architecture caffenet \
  --initialization "$ASSETS/initialization.pt" --seed 0 --steps 70000
python -m rcnn features --voc-root "$VOC_ROOT" --split trainval \
  --proposals "$RUN_DIR/proposals_trainval" --checkpoint "$RUN_DIR/cnn.pt" \
  --output "$RUN_DIR/features_trainval" --device "$DEVICE" --batch-size "$BATCH_SIZE"
python -m rcnn svm --features "$RUN_DIR/features_trainval" --output "$RUN_DIR/svm.npz"
python -m rcnn bbox --features "$RUN_DIR/features_trainval" --output "$RUN_DIR/bbox.npz"
python scripts/import_selective_search.py --voc-root "$VOC_ROOT" --split test \
  --mat "$ASSETS/selective_search_boxes/voc_2007_test.mat" --output "$RUN_DIR/proposals_test"
python -m rcnn evaluate --voc-root "$VOC_ROOT" --split test \
  --proposals "$RUN_DIR/proposals_test" --checkpoint "$RUN_DIR/cnn.pt" \
  --svm "$RUN_DIR/svm.npz" --bbox "$RUN_DIR/bbox.npz" \
  --output "$RUN_DIR/evaluation" --device "$DEVICE" --batch-size "$BATCH_SIZE"

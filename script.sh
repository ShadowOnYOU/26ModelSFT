#!/bin/bash
set -euo pipefail

# Qwen2.5-Coder-1.5B FIM SFT local-data training demo.
# Start from ./dataset/data raw parquet/json/jsonl files and train with existing MCore weights.

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../../../.." && pwd)"
cd "${ROOT_DIR}"

export HCCL_CONNECT_TIMEOUT=1200
export CUDA_DEVICE_MAX_CONNECTIONS=1

if [ -f /usr/local/Ascend/ascend-toolkit/set_env.sh ]; then
  source /usr/local/Ascend/ascend-toolkit/set_env.sh
fi

step_fail() {
  echo "FAILED: $1"
  exit 1
}

has_hf_weights() {
  compgen -G "${HF_MODEL_DIR}/model.safetensors" >/dev/null || \
  compgen -G "${HF_MODEL_DIR}/model-*.safetensors" >/dev/null || \
  compgen -G "${HF_MODEL_DIR}/pytorch_model.bin" >/dev/null || \
  compgen -G "${HF_MODEL_DIR}/pytorch_model-*.bin" >/dev/null
}

has_mcore_weights() {
  [ -f "${MCORE_DIR}/latest_checkpointed_iteration.txt" ] && \
  find "${MCORE_DIR}" -name model_optim_rng.pt -print -quit | grep -q .
}

MODEL_NAME="Qwen_Qwen2.5-Coder-1.5B"
HF_MODEL_DIR="./model_from_hf/qwen25-coder-1point5b-hf"
MCORE_DIR="./model_weights/qwen25-coder-1point5b-mcore"
LOCAL_FIM_DATA_DIR="./dataset/data"

TRAIN_DATA_DIR="./alpaca_fim_train_dataset"
FIM_SFT_DATASET_FILE="${TRAIN_DATA_DIR}/alpaca_fim_sft.json"
FIM_SFT_DATA_PATH="${TRAIN_DATA_DIR}/alpaca_fim_sft_qwen25_coder"
RUN_NAME="$(date +%Y%m%d_%H%M%S)"
CKPT_SAVE_DIR="./ckpt_train_qwen25_coder_fim_sft/${RUN_NAME}"
LOG_FILE="./logs/train_qwen25_coder_fim_sft_local_data_${RUN_NAME}.log"

FIM_SFT_PY="${SCRIPT_DIR}/../../fim/data_convert_qwen25_fim_sft.py"

FIM_PREFIX_COL="prompt"
FIM_SUFFIX_COL="suffix"
FIM_MIDDLE_COL="canonical_solution"
FIM_MAX_SFT_SAMPLES="0"

MASTER_ADDR="${MASTER_ADDR:-localhost}"
MASTER_PORT="${MASTER_PORT:-6010}"
NNODES=1
NODE_RANK=0
NPUS_PER_NODE=1

TP=1
PP=1
MBS=2
GBS=16
SEQ_LEN=4096
TRAIN_ITERS=45000
SAVE_INTERVAL=5000
DATA_SPLIT="100,0,0"

echo "[0/5] Check local files"
[ -d "${HF_MODEL_DIR}" ] || step_fail "missing HF model dir: ${HF_MODEL_DIR}"
has_hf_weights || step_fail "missing HF model weights in ${HF_MODEL_DIR}"
[ -f "${HF_MODEL_DIR}/tokenizer.json" ] || step_fail "missing tokenizer.json in ${HF_MODEL_DIR}"
[ -d "${MCORE_DIR}" ] || step_fail "missing MCore dir: ${MCORE_DIR}"
has_mcore_weights || step_fail "missing MCore checkpoint under ${MCORE_DIR}"
[ -d "${LOCAL_FIM_DATA_DIR}" ] || step_fail "missing local dataset dir: ${LOCAL_FIM_DATA_DIR}"
find "${LOCAL_FIM_DATA_DIR}" \( -name "*.parquet" -o -name "*.json" -o -name "*.jsonl" \) -print -quit | grep -q . || \
  step_fail "no parquet/json/jsonl files under ${LOCAL_FIM_DATA_DIR}"
[ -f "${FIM_SFT_PY}" ] || step_fail "missing converter: ${FIM_SFT_PY}"

mkdir -p "${TRAIN_DATA_DIR}" "${CKPT_SAVE_DIR}" "$(dirname "${LOG_FILE}")"

echo "[1/5] Convert raw local FIM data"
python3 "${FIM_SFT_PY}" \
  --input-file "${LOCAL_FIM_DATA_DIR}" \
  --prefix-col "${FIM_PREFIX_COL}" \
  --suffix-col "${FIM_SUFFIX_COL}" \
  --middle-col "${FIM_MIDDLE_COL}" \
  --max-samples "${FIM_MAX_SFT_SAMPLES}" \
  --output "${FIM_SFT_DATASET_FILE}"

[ -s "${FIM_SFT_DATASET_FILE}" ] || step_fail "empty FIM SFT json: ${FIM_SFT_DATASET_FILE}"

echo "[2/5] Preprocess FIM SFT data"
python3 preprocess_data.py \
  --input "${FIM_SFT_DATASET_FILE}" \
  --handler-name AlpacaStyleInstructionHandler \
  --tokenizer-name-or-path "${HF_MODEL_DIR}" \
  --tokenizer-type PretrainedFromHF \
  --output-prefix "${FIM_SFT_DATA_PATH}" \
  --seq-length "${SEQ_LEN}" \
  --workers 8 \
  --log-interval 1000 \
  --prompt-type qwen

ls "${FIM_SFT_DATA_PATH}"* >/dev/null 2>&1 || step_fail "missing preprocessed dataset prefix: ${FIM_SFT_DATA_PATH}"

DISTRIBUTED_ARGS="
  --nproc_per_node ${NPUS_PER_NODE} \
  --nnodes ${NNODES} \
  --node_rank ${NODE_RANK} \
  --master_addr ${MASTER_ADDR} \
  --master_port ${MASTER_PORT}
"

GPT_ARGS="
  --finetune \
  --stage sft \
  --prompt-type qwen \
  --is-instruction-dataset \
  --variable-seq-lengths \
  --tokenizer-not-use-fast \
  --use-mcore-models \
  --tensor-model-parallel-size ${TP} \
  --pipeline-model-parallel-size ${PP} \
  --num-layers 28 \
  --hidden-size 1536 \
  --ffn-hidden-size 8960 \
  --num-attention-heads 12 \
  --group-query-attention \
  --num-query-groups 2 \
  --tokenizer-type PretrainedFromHF \
  --tokenizer-name-or-path ${HF_MODEL_DIR} \
  --seq-length ${SEQ_LEN} \
  --max-position-embeddings ${SEQ_LEN} \
  --micro-batch-size ${MBS} \
  --global-batch-size ${GBS} \
  --make-vocab-size-divisible-by 1 \
  --padded-vocab-size 151936 \
  --rotary-base 1000000 \
  --train-iters ${TRAIN_ITERS} \
  --lr 7.5e-7 \
  --min-lr 7.5e-8 \
  --weight-decay 0.0 \
  --lr-decay-style cosine \
  --lr-warmup-fraction 0.01 \
  --clip-grad 1.0 \
  --adam-beta1 0.9 \
  --adam-beta2 0.95 \
  --add-qkv-bias \
  --disable-bias-linear \
  --attention-dropout 0.0 \
  --init-method-std 0.02 \
  --hidden-dropout 0.0 \
  --position-embedding-type rope \
  --normalization RMSNorm \
  --norm-epsilon 1e-6 \
  --swiglu \
  --use-flash-attn \
  --use-rotary-position-embeddings \
  --no-masked-softmax-fusion \
  --attention-softmax-in-fp32 \
  --initial-loss-scale 4096 \
  --no-gradient-accumulation-fusion \
  --no-load-optim \
  --no-load-rng \
  --seed 42 \
  --bf16
"

DATA_ARGS="
  --data-path ${FIM_SFT_DATA_PATH} \
  --split ${DATA_SPLIT}
"

OUTPUT_ARGS="
  --log-interval 1 \
  --save-interval ${SAVE_INTERVAL} \
  --eval-interval ${TRAIN_ITERS} \
  --eval-iters 0 \
  --log-throughput
"

echo "[3/5] Start FIM SFT training"
echo "model=${MODEL_NAME}"
echo "data=${FIM_SFT_DATA_PATH}"
echo "checkpoint=${CKPT_SAVE_DIR}"
echo "log=${LOG_FILE}"
echo "master_port=${MASTER_PORT}"

torchrun ${DISTRIBUTED_ARGS} posttrain_gpt.py \
  ${GPT_ARGS} \
  ${DATA_ARGS} \
  ${OUTPUT_ARGS} \
  --distributed-backend nccl \
  --load "${MCORE_DIR}" \
  --save "${CKPT_SAVE_DIR}" \
  | tee "${LOG_FILE}"

echo "[4/5] Check training output"
[ -n "$(ls -A "${CKPT_SAVE_DIR}" 2>/dev/null)" ] || step_fail "empty checkpoint dir: ${CKPT_SAVE_DIR}"

echo "[5/5] Done"
echo "dataset: ${FIM_SFT_DATA_PATH}"
echo "checkpoint: ${CKPT_SAVE_DIR}"
echo "log: ${LOG_FILE}"

python epd_load_balance_proxy_layerwise_server_example.py \
    --host 127.0.0.1 --port 8001 \
    --model-path /mnt/model/model_weights/models/Qwen/Qwen3-VL-8B-Instruct \
    --visible-devices 8 9 10 11 12 13 14 15 \
    --encode-threshold 1000 \
    --prefill-threshold 1000 \
    --decode-threshold 1000 \
    --scale-interval 0.5
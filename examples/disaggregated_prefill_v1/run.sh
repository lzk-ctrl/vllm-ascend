python load_balance_proxy_server_example.py \
    --port 8000 \
    --model-path /mnt/model/model_weights/models/Qwen/Qwen3-8B/ \
    --visible-devices 8 9 10 11 12 13 \
    --prefill-threshold 3000 \
    --decode-threshold 5000
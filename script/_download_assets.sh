cd assets
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
for file in background_texture.zip objects.zip embodiments.zip; do
  aria2c --continue=true --max-connection-per-server=16 --split=16 \
    --min-split-size=1M --file-allocation=none --max-tries=0 --retry-wait=5 \
    --timeout=60 --connect-timeout=20 --summary-interval=30 \
    --dir=. --out="$file" "$HF_ENDPOINT/datasets/TianxingChen/RoboTwin2.0/resolve/main/$file"
done

# background_texture
unzip background_texture.zip
rm -rf background_texture.zip

# embodiments
unzip embodiments.zip
rm -rf embodiments.zip

# objects
unzip objects.zip
rm -rf objects.zip

cd ..
echo "Configuring Path ..."
python ./script/update_embodiment_config_path.py
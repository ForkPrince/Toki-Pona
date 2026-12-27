#!/bin/sh
set -eu
dir="${1:-models}"
mkdir -p "$dir"
download() {
    url="$1"
    file="$2"
    sha="$3"
    if [ -f "$dir/$file" ] && echo "$sha  $dir/$file" | sha256sum -c - >/dev/null 2>&1; then
        return
    fi
    curl -fL --retry 3 -o "$dir/$file.tmp" "$url"
    echo "$sha  $dir/$file.tmp" | sha256sum -c -
    mv "$dir/$file.tmp" "$dir/$file"
}
download "https://huggingface.co/Zetaphor/m2m100_418m_tokipona/resolve/3f409bff77cb958f9d9ec3c1c6a00af2e3e237cb/model.safetensors" "m2m100.safetensors" "9b8bbc8b4a6821e79b2b0ba4b823a7ce3e3df55d9db3d4a67c14b1e28bb6c089"
download "https://huggingface.co/facebook/m2m100_418M/resolve/55c2e61bbf05dfb8d7abccdc3fae6fc8512fd636/vocab.json" "m2m100-vocab.json" "b6e77e474aeea8f441363aca7614317c06381f3eacfe10fb9856d5081d1074cc"
download "https://huggingface.co/facebook/m2m100_418M/resolve/55c2e61bbf05dfb8d7abccdc3fae6fc8512fd636/sentencepiece.bpe.model" "sentencepiece.bpe.model" "d8f7c76ed2a5e0822be39f0a4f95a55eb19c78f4593ce609e2edbc2aea4d380a"
download "https://huggingface.co/adamthekiwi/toki-pona-gpt2-alpaca-best/resolve/53ba70fc193cc51d3fee3bb97353e3720fdfc88a/model.safetensors" "gpt2.safetensors" "d1922566651bde68c8f4c7e6cf4dffa1d0d49891c854bd312aa19a87e71cdcf1"
download "https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/vocab.json" "gpt2-vocab.json" "196139668be63f3b5d6574427317ae82f612a97c5d1cdaf36ed2256dbf636783"
download "https://huggingface.co/openai-community/gpt2/resolve/607a30d783dfa663caf39e06633721c8d4cfcd7e/merges.txt" "gpt2-merges.txt" "1ce1664773c50f3e0cc8842619a93edc4624525b728b188a9e0be33b7726adc5"

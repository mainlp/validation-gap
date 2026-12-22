#!/bin/bash

# Common parameters
CACHE_DIR=""
TEMPLATES=("0" "1" "2" "3" "4" "5" "6" "7")
MODELS=("meta-llama/Llama-3.2-3B-Instruct" "microsoft/Phi-3-mini-4k-instruct" "Qwen/Qwen2.5-1.5B-Instruct" "Qwen/Qwen2.5-Math-1.5B-Instruct")
OPERATIONS=("addition" "subtraction" "multiplication" "division")

# Generate and filter full dataset for each model, template, and operation
for template in "${TEMPLATES[@]}"; do
    for operation in "${OPERATIONS[@]}"; do
        if [[ "$operation" == "addition" || "$operation" == "subtraction" ]]; then
            subsamples=10
        else
            subsamples=20
        fi

        echo "----------------------------------------------------------------------"
        echo "Generating dataset for template ${template} and operation ${operation}"
        echo "----------------------------------------------------------------------"

        python ./scripts/gen_math_data.py \
            --cache_dir "$CACHE_DIR" \
            --data_dir "./data/math" \
            --samples 100000 \
            --subsamples $subsamples \
            --template "$template" \
            --operations "$operation"
    done

    echo "----------------------------------------------------------------------"
    echo "Filtering dataset for template ${template}"
    echo "----------------------------------------------------------------------"

    for model in "${MODELS[@]}"; do
        echo "----------"
        echo "Filtering dataset for model ${model}"
        echo "----------"

        python ./scripts/filter_math_data.py \
            --cache_dir "$CACHE_DIR" \
            --data_dir "./data/math" \
            --template "$template" \
            --model "$model" \
            --batch_size 256 \
            --dtype "bfloat16" \
            --operations "${OPERATIONS[@]}"

        echo "----------"
    done
done

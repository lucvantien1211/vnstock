#!/bin/bash
set -e

dow=$(date +%u)
if [[ $dow -ge 6 ]]; then
  echo "Weekend ($(date '+%F %T %Z')) — skip."
  exit 0
fi

export http_proxy=http://118.70.7.230:80/
export https_proxy=http://118.70.7.230:80/

cd /home/ubuntu/vnstock/backend/services/training_model

PROJECT_ROOT=$(pwd)
SCRIPTS_DIR="$PROJECT_ROOT/scripts"

if [ ! -d "$SCRIPTS_DIR" ]; then
    echo "Error: Scripts directory not found at '$SCRIPTS_DIR'."
    echo "Please run this script from the project root directory."
    exit 1
fi

echo "=================================================="
echo "Starting Daily MLOps Pipeline: $(date)"
echo "=================================================="

# Step 1: Run Data Collection
echo "\n[Step 1/5] Running Data Collection..."
python3 "$SCRIPTS_DIR/run_data_collection.py"
echo "Data Collection finished."

# Define strategies based on user request (2, 30, 90)
STRATEGIES=("2" "30" "90")

# Loop through each strategy to run the rest of the pipeline
for STRATEGY in "${STRATEGIES[@]}"
do
    echo "\n=================================================="
    echo "Processing Strategy: $STRATEGY"
    echo "=================================================="

    # Step 2: Run Preprocessing
    echo "\n[Step 2/5] Running Preprocessing for $STRATEGY..."
    python3 "$SCRIPTS_DIR/run_preprocessing.py" --strategy "$STRATEGY"
    echo "Preprocessing for $STRATEGY finished."

    # Step 3: Run Feature Selection
    echo "\n[Step 3/5] Running Feature Selection for $STRATEGY..."
    python3 "$SCRIPTS_DIR/run_feature_selection.py" --strategy "$STRATEGY"
    echo "Feature Selection for $STRATEGY finished."

    # Step 4: Run Training Pipeline
    echo "\n[Step 4/5] Running Training Pipeline for $STRATEGY..."
    python3 "$SCRIPTS_DIR/run_training_pipeline.py" --hypertune --strategy "$STRATEGY"
    echo "Training for $STRATEGY finished."

    # Step 5: Run Inference
    echo "\n[Step 5/5] Running Inference for $STRATEGY..."
    python3 "$SCRIPTS_DIR/run_inference.py" --strategy "$STRATEGY"
    echo "Inference for $STRATEGY finished."

    # Step 6: Calculate Percentage Returns
    echo "\n[Step 6] Calculating Percentage Returns for $STRATEGY..."
    python3 "$SCRIPTS_DIR/run_calc_pct_return.py" --strategy "$STRATEGY"
    echo "Percentage Returns calculation for $STRATEGY finished."

    # Step 7: Generate General Predictions
    echo "\n[Step 7] Generating General Predictions for $STRATEGY..."
    python3 "$SCRIPTS_DIR/insert_general_pred.py" --top 50 --strategy "$STRATEGY"
    echo "General Predictions for $STRATEGY finished."

    # Step 8: Generate Suggest Buy Recommendations for each User
    echo "\n[Step 8] Generating Suggest Buy Recommendations for $STRATEGY..."
    python3 "$SCRIPTS_DIR/insert_sugg_buy.py" --top 50 --strategy "$STRATEGY"
    echo "Suggest Buy Recommendations for $STRATEGY finished."
done

# Step 9: Update Suggest Sell Recommendations
echo "\n[Step 9] Updating Suggest Sell Recommendations for sample user"
python3 "$SCRIPTS_DIR/update_sugg_sell.py"

echo "\n=================================================="
echo "Daily MLOps Pipeline finished successfully: $(date)"
echo "=================================================="

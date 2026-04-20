conda run --no-capture-output -n MLE python -u deepcubea.py evaluate \
  --checkpoint checkpoints/latest.pt \
  --depths 16 18 20\
  --samples 20 \
  --search-samples 5 \
  --search-batch-size 10000 \
  --search-max-generated-nodes 10000000 \
  --search-path-cost-weight 0.6 \
  --device cuda
import json
import random

INPUT_FILE = "data/train.jsonl"

TRAIN_FILE = "data/train.jsonl"
VALID_FILE = "data/valid.jsonl"
TEST_FILE = "data/test.jsonl"

# Read all examples
with open(INPUT_FILE, "r") as f:
    lines = f.readlines()

# Shuffle dataset
random.shuffle(lines)

total = len(lines)

# Split sizes
train_end = int(total * 0.8)
valid_end = int(total * 0.9)

train_data = lines[:train_end]
valid_data = lines[train_end:valid_end]
test_data = lines[valid_end:]

# Save train
with open(TRAIN_FILE, "w") as f:
    f.writelines(train_data)

# Save valid
with open(VALID_FILE, "w") as f:
    f.writelines(valid_data)

# Save test
with open(TEST_FILE, "w") as f:
    f.writelines(test_data)

print(f"Total examples: {total}")
print(f"Train: {len(train_data)}")
print(f"Valid: {len(valid_data)}")
print(f"Test: {len(test_data)}")
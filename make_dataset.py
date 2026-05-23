import fitz
import json
import re
from mlx_lm import load, generate

PDF_PATH = "cement.pdf"
OUTPUT_FILE = "data/train.jsonl"
PROGRESS_FILE = "progress.txt"

# Load model + tokenizer
model_data = load("Qwen/Qwen2.5-3B-Instruct")

model = model_data[0]
tokenizer = model_data[1]

# Open PDF
doc = fitz.open(PDF_PATH)

all_text = ""

# Extract text safely
for page in doc:
    text = page.get_text()

    if isinstance(text, str):
        all_text += text + " "

# Clean whitespace
all_text = re.sub(r"\s+", " ", all_text)

# Better sentence splitting
chunks = re.split(r'(?<=[.!?])\s+', all_text)

print(f"Total chunks found: {len(chunks)}")

# Resume support
start_index = 0

try:
    with open(PROGRESS_FILE, "r") as f:
        start_index = int(f.read().strip())

    print(f"Resuming from chunk {start_index}")

except:
    print("Starting fresh...")

saved_count = 0

# Garbage filters
bad_words = [
    "copyright",
    "isbn",
    "author",
    "peer review",
    "acknowledgments",
    "contents",
    "foreword",
    "references"
]

# Process ALL chunks
for idx, chunk in enumerate(chunks[start_index:], start=start_index):

    chunk = chunk.strip()

    # Skip tiny chunks
    if len(chunk) < 120:
        continue

    # Skip garbage sections
    if any(word in chunk.lower() for word in bad_words):
        continue

    prompt = f"""
You are generating training data for a cement industry AI assistant.

TASK:
Convert the provided research text into EXACTLY ONE useful training example.

STRICT RULES:
- Output ONLY ONE valid JSON object
- No markdown
- No explanations
- No notes
- No code blocks
- Single line only
- Make the question useful and technical
- Ignore names, titles, and administrative text

FORMAT:
{{"prompt":"question","completion":"answer"}}

TEXT:
{chunk}
"""

    try:

        response = generate(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=180
        )

        generated_text = response.strip()

        # Extract first JSON object only
        match = re.search(r'\{.*?\}', generated_text)

        if not match:
            print(f"FAILED chunk {idx}: No JSON found")
            continue

        json_text = match.group(0)

        data = json.loads(json_text)

        # Validate keys
        if "prompt" not in data or "completion" not in data:
            print(f"FAILED chunk {idx}: Missing keys")
            continue

        # Save JSONL
        with open(OUTPUT_FILE, "a") as f:
            f.write(json.dumps(data) + "\n")

        saved_count += 1

        # Save progress
        with open(PROGRESS_FILE, "w") as f:
            f.write(str(idx + 1))

        print(f"Saved {saved_count}: {data['prompt']}")

    except Exception as e:
        print(f"FAILED chunk {idx}: {e}")

print(f"\nFinished. Total saved examples: {saved_count}")
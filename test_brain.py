from mlx_lm import load, generate

# 1. Load the base model and your trained LoRA adapter
model, tokenizer = load("Qwen/Qwen2.5-3B-Instruct", adapter_path="adapters")

# 2. Define the exact system prompt you used during training
system_prompt = "You are a rigid engineering logic engine. Never use lists, filler words, or summaries. Respond in a single, brutal causal step."

# 3. The question (Notice I added spaces, since your terminal prompt had no spaces!)
user_question = "If pore closure reduces CO2 diffusivity what happens to local CO2 pressure near the reaction front?"

# 4. We let the tokenizer handle the ChatML tags safely
messages = [
    {"role": "system", "content": system_prompt},
    {"role": "user", "content": user_question}
]

# This magically converts the dictionary into the PERFECT <|im_start|> string
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

print(f"--- SENT TO MODEL ---\n{prompt}\n---------------------")

# 5. Generate the response
response = generate(
    model, 
    tokenizer, 
    prompt=prompt, 
    max_tokens=10000, 
    verbose=True
)

print(f"\n--- BRIXTABRAIN RESPONSE ---\n{response}")
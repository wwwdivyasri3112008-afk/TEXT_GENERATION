from transformers import pipeline
import pandas as pd
# Load GPT-2 model
generator = pipeline("text-generation", model="gpt2")

# Read prompt(s) from file
with open("dataset/prompt.txt", "r", encoding="utf-8") as f:
    prompts = [line.strip() for line in f if line.strip()]

results = []
temperatures = [0.2, 0.7, 1.0]
top_k_values = [20, 50, 100]
for prompt in prompts:
    for temp in temperatures:
        for top_k in top_k_values:
            output = generator(prompt, max_new_tokens=50,
                               temperature=temp, top_k=top_k, do_sample=True)
            results.append({
                "Prompt": prompt,
                "Temperature": temp,
                "Top_K": top_k,
                "Generated_Text": output[0]["generated_text"]
            })

df = pd.DataFrame(results)
df.to_csv("dataset/text_generation_results.csv", index=False)
print("Results saved to dataset/text_generation_results.csv")
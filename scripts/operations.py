from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid")

df_ollama = pd.read_csv(ROOT / 'data/ollama_metadata.csv')
df_claude = pd.read_csv(ROOT / 'data/claude_metadata.csv')

# Convert Ollama nanoseconds to seconds
df_ollama['duration_sec'] = df_ollama['total_duration_ns'] / 1e9

# Claude's duration_sec is already in seconds

plt.figure(figsize=(10, 4))

plot_data = pd.DataFrame({
    'Duration': pd.concat([
        df_ollama['duration_sec'],
        df_claude['duration_sec']
    ], ignore_index=True),
    'Source': ['Ollama'] * len(df_ollama) + ['Claude'] * len(df_claude)
})

sns.boxplot(
    x='Duration',
    y='Source',
    hue='Source',
    data=plot_data,
    palette="coolwarm",
    legend=False
)

plt.title("Time per Review")
plt.xlabel("Seconds")
plt.savefig(ROOT / "results/latency.png", dpi=150)
plt.close()

backlog_size = 50000

avg_ollama = df_ollama['duration_sec'].mean()
avg_claude = df_claude['duration_sec'].mean()

ollama_time_hours = (avg_ollama * backlog_size) / 3600
claude_time_hours = (avg_claude * backlog_size) / 3600

print(f"--- Time to Process {backlog_size} Reviews ---")
print(f"Local (Ollama): {ollama_time_hours:.1f} hours ({ollama_time_hours/24:.1f} days)")
print(f"Cloud (Claude): {claude_time_hours:.1f} hours")

# Pricing (per 1M tokens)
# Provisional prices from the previous code
PRICE_INPUT = 0.10
PRICE_OUTPUT = 0.50

# Average tokens per review
avg_input = df_claude['input_tokens'].mean()
avg_output = df_claude['output_tokens'].mean()

# Total tokens for backlog
total_input_millions = (avg_input * backlog_size) / 1_000_000
total_output_millions = (avg_output * backlog_size) / 1_000_000

# Total Cost
cost_input = total_input_millions * PRICE_INPUT
cost_output = total_output_millions * PRICE_OUTPUT
total_bill = cost_input + cost_output

print(f"--- Projected Bill for {backlog_size} Reviews ---")
print(f"Total Input Cost:  ${cost_input:.2f}")
print(f"Total Output Cost: ${cost_output:.2f}")
print(f"TOTAL ESTIMATED:   ${total_bill:.2f}")

# Check for missing values
print("\n--- MISSING VALUES: OLLAMA ---")
print(df_ollama.isna().sum())

print("\n--- MISSING VALUES: CLAUDE ---")
print(df_claude.isna().sum())

# Identify failed runs
ollama_failed = (
    df_ollama['duration_sec'].isna() |
    (df_ollama['duration_sec'] <= 0)
)

claude_failed = (
    df_claude['duration_sec'].isna() |
    (df_claude['duration_sec'] <= 0) |
    df_claude['input_tokens'].isna() |
    df_claude['output_tokens'].isna() |
    (df_claude['stop_reason'] != 'end_turn')
)

# Calculate error rates
ollama_error_rate = ollama_failed.mean()
claude_error_rate = claude_failed.mean()

print("\n--- ERROR RATE ---")

print(f"Ollama failed runs: {ollama_failed.sum()}/{len(df_ollama)}")
print(f"Ollama error rate: {ollama_error_rate:.2%}")

print(f"Claude failed runs: {claude_failed.sum()}/{len(df_claude)}")
print(f"Claude error rate: {claude_error_rate:.2%}")

# Compare average processing speed
speedup = avg_ollama / avg_claude

print("\n--- SPEED COMPARISON ---")

print(f"Ollama average: {avg_ollama:.2f} seconds")
print(f"Claude average: {avg_claude:.2f} seconds")

print(f"Ollama median: {df_ollama['duration_sec'].median():.2f} seconds")
print(f"Claude median: {df_claude['duration_sec'].median():.2f} seconds")

print(f"Speed ratio: {speedup:.2f}x")

# Additional waiting time in Claude pipeline
claude_pipeline_hours = ((avg_claude + 0.2) * backlog_size) / 3600

time_saved = ollama_time_hours - claude_pipeline_hours

print(f"Claude including waiting time: {claude_pipeline_hours:.2f} hours")
print(f"Estimated time saved: {time_saved:.2f} hours")

# Claude Sonnet 5.5 pricing per 1M tokens
SONNET_PRICE_INPUT = 2.00
SONNET_PRICE_OUTPUT = 10.00

sonnet_cost_input = total_input_millions * SONNET_PRICE_INPUT
sonnet_cost_output = total_output_millions * SONNET_PRICE_OUTPUT

sonnet_total_bill = sonnet_cost_input + sonnet_cost_output

print("\n--- CLAUDE SONNET 5.5 COSTS ---")

print(f"Total Input Cost: ${sonnet_cost_input:.2f}")
print(f"Total Output Cost: ${sonnet_cost_output:.2f}")
print(f"TOTAL ESTIMATED: ${sonnet_total_bill:.2f}")

# Batch API offers a 50% discount
haiku_batch_bill = total_bill * 0.5
sonnet_batch_bill = sonnet_total_bill * 0.5

print("\n--- MESSAGE BATCHES API ---")

print(f"Haiku standard: ${total_bill:.2f}")
print(f"Haiku batch: ${haiku_batch_bill:.2f}")
print(f"Haiku savings: ${total_bill - haiku_batch_bill:.2f}")

print(f"Sonnet standard: ${sonnet_total_bill:.2f}")
print(f"Sonnet batch: ${sonnet_batch_bill:.2f}")
print(f"Sonnet savings: ${sonnet_total_bill - sonnet_batch_bill:.2f}")

# Google Gemini 2.5 Flash-Lite pricing
GOOGLE_PRICE_INPUT = 0.10
GOOGLE_PRICE_OUTPUT = 0.40

google_cost_input = total_input_millions * GOOGLE_PRICE_INPUT
google_cost_output = total_output_millions * GOOGLE_PRICE_OUTPUT

google_total_bill = google_cost_input + google_cost_output

print("\n--- GOOGLE GEMINI COSTS ---")

print(f"Total Input Cost: ${google_cost_input:.2f}")
print(f"Total Output Cost: ${google_cost_output:.2f}")
print(f"TOTAL ESTIMATED: ${google_total_bill:.2f}")

# OpenAI GPT-6 Luna pricing
OPENAI_PRICE_INPUT = 0.10
OPENAI_PRICE_OUTPUT = 0.50

openai_cost_input = total_input_millions * OPENAI_PRICE_INPUT
openai_cost_output = total_output_millions * OPENAI_PRICE_OUTPUT

openai_total_bill = openai_cost_input + openai_cost_output

print("\n--- OPENAI COSTS ---")

print(f"Total Input Cost: ${openai_cost_input:.2f}")
print(f"Total Output Cost: ${openai_cost_output:.2f}")
print(f"TOTAL ESTIMATED: ${openai_total_bill:.2f}")

# Compare total API costs
print("\n--- TOTAL COST COMPARISON ---")

print(f"Claude Haiku 5.5: ${total_bill:.2f}")
print(f"Claude Haiku 5.5 Batch: ${haiku_batch_bill:.2f}")

print(f"Claude Sonnet 5.5: ${sonnet_total_bill:.2f}")
print(f"Claude Sonnet 5.5 Batch: ${sonnet_batch_bill:.2f}")

print(f"OpenAI GPT-6 Luna: ${openai_total_bill:.2f}")

print(f"Google Gemini 2.5 Flash-Lite: ${google_total_bill:.2f}")

# Reduce the system prompt by 250 tokens per review
tokens_saved = 250

new_avg_input = max(avg_input - tokens_saved, 0)

new_total_input_millions = (
    new_avg_input * backlog_size
) / 1_000_000

new_cost_input = new_total_input_millions * PRICE_INPUT

new_total_bill = new_cost_input + cost_output

cost_savings = total_bill - new_total_bill

savings_percent = (cost_savings / total_bill) * 100

print("\n--- PROMPT OPTIMISATION ---")

print(f"Original average input tokens: {avg_input:.1f}")
print(f"Optimised average input tokens: {new_avg_input:.1f}")

print(f"Original total cost: ${total_bill:.2f}")
print(f"Optimised total cost: ${new_total_bill:.2f}")

print(f"Total savings: ${cost_savings:.2f}")
print(f"Percentage saved: {savings_percent:.2f}%")

# Final comparison
print("\n--- FINAL VERDICT ---")

print(f"Ollama error rate: {ollama_error_rate:.2%}")
print(f"Claude error rate: {claude_error_rate:.2%}")

print(f"Ollama processing time: {ollama_time_hours:.2f} hours")
print(f"Claude processing time: {claude_pipeline_hours:.2f} hours")

print(f"Time saved: {time_saved:.2f} hours")

print(f"Ollama API costs: $0.00")
print(f"Claude API costs: ${total_bill:.2f}")
print(f"Claude Batch API costs: ${haiku_batch_bill:.2f}")

if time_saved > 0:
    cost_per_hour_saved = total_bill / time_saved

    print(f"Cost per hour saved: ${cost_per_hour_saved:.2f}")
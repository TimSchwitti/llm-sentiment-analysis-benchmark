from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from sklearn.metrics import mean_absolute_error

# Setting a theme for our charts
sns.set_theme(style="whitegrid")

# 1. Load Ground Truths, Predictions and Metadata
df_truth = pd.read_csv(ROOT / 'data/labeled_reviews.csv')
df_local = pd.read_csv(ROOT / 'data/ollama_aspects.csv')
df_cloud = pd.read_csv(ROOT / 'data/claude_aspects.csv')

df_meta_local = pd.read_csv(ROOT / 'data/ollama_metadata.csv')
df_meta_cloud = pd.read_csv(ROOT / 'data/claude_metadata.csv')

# Public benchmark omits original text and evidence quotes.
for frame, columns in [(df_truth, ['text']), (df_local, ['overall_quote','food_quality_quote','service_quote','value_quote','ambience_quote']), (df_cloud, ['overall_quote','food_quality_quote','service_quote','value_quote','ambience_quote'])]:
    for column in columns:
        if column not in frame:
            frame[column] = pd.NA
# 2. Rename columns
df_truth = df_truth.rename(columns={
    'ground_truth__overall': 'overall_human',
    'ground_truth__food': 'food_human',
    'ground_truth__service': 'service_human',
    'ground_truth__price': 'price_human',
    'ground_truth__ambiance': 'ambiance_human',
    'text': 'review_text'
})

df_local = df_local.rename(columns={
    'overall_score': 'overall_local',
    'food_quality_score': 'food_local',
    'service_score': 'service_local',
    'value_score': 'price_local',
    'ambience_score': 'ambiance_local',
    'overall_quote': 'overall_quote_local',
    'food_quality_quote': 'food_quote_local',
    'service_quote': 'service_quote_local',
    'value_quote': 'price_quote_local',
    'ambience_quote': 'ambiance_quote_local'
})

df_cloud = df_cloud.rename(columns={
    'overall_score': 'overall_cloud',
    'food_quality_score': 'food_cloud',
    'service_score': 'service_cloud',
    'value_score': 'price_cloud',
    'ambience_score': 'ambiance_cloud',
    'overall_quote': 'overall_quote_cloud',
    'food_quality_quote': 'food_quote_cloud',
    'service_quote': 'service_quote_cloud',
    'value_quote': 'price_quote_cloud',
    'ambience_quote': 'ambiance_quote_cloud'
})

# 3. Merge the datasets on review_id
df_merged = pd.merge(
    df_truth,
    df_local,
    on='review_id',
    how='left',
    validate='one_to_one'
)

df_merged = pd.merge(
    df_merged,
    df_cloud,
    on='review_id',
    how='left',
    validate='one_to_one'
)

# Define aspects and models
aspects = ['overall', 'food', 'service', 'price', 'ambiance']
models = ['local', 'cloud']

# 4. Calculate Accuracy and Consistency
metrics = []

for aspect in aspects:
    for model in models:

        human_col = f'{aspect}_human'
        model_col = f'{aspect}_{model}'
        error_col = f'{aspect}_AE_{model}'

        # Remove missing scores for MAE calculation
        df_clean = df_merged.dropna(
            subset=[human_col, model_col]
        )

        # Calculate Mean Absolute Error
        if not df_clean.empty:
            mae = mean_absolute_error(
                df_clean[human_col],
                df_clean[model_col]
            )
        else:
            mae = np.nan

        # Calculate Absolute Error for each review
        df_merged[error_col] = abs(
            df_merged[human_col] -
            df_merged[model_col]
        )

        # Calculate Standard Deviation of Absolute Errors
        std_dev = df_merged[error_col].std()

        metrics.append({
            'aspect': aspect,
            'model': model,
            'MAE': mae,
            'std_dev': std_dev,
            'compared_scores': len(df_clean)
        })

df_metrics = pd.DataFrame(metrics)

print("--- ACCURACY AND CONSISTENCY ---")
print(df_metrics.round(4).to_string(index=False))

# 5. Visualize Mean Absolute Error
plt.figure(figsize=(10, 5))

sns.barplot(
    data=df_metrics,
    x='aspect',
    y='MAE',
    hue='model'
)

plt.title('Mean Absolute Error: Local vs. Cloud')
plt.xlabel('Aspect')
plt.ylabel('Mean Absolute Error')
plt.tight_layout()
plt.savefig(ROOT / "results/mae.png", dpi=150)
plt.close()

# 6. Visualize Standard Deviation
plt.figure(figsize=(10, 5))

sns.barplot(
    data=df_metrics,
    x='aspect',
    y='std_dev',
    hue='model'
)

plt.title('Standard Deviation of Errors: Local vs. Cloud')
plt.xlabel('Aspect')
plt.ylabel('Standard Deviation')
plt.tight_layout()
plt.savefig(ROOT / "results/error_std.png", dpi=150)
plt.close()

# 7. Prepare individual errors for Boxplot and Error Autopsy
error_results = []

for aspect in aspects:
    for model in models:

        for index, row in df_merged.iterrows():

            error_results.append({
                'review_id': row['review_id'],
                'review_text': row['review_text'],
                'aspect': aspect,
                'model': model,
                'human_score': row[f'{aspect}_human'],
                'local_score': row[f'{aspect}_local'],
                'cloud_score': row[f'{aspect}_cloud'],
                'local_quote': row[f'{aspect}_quote_local'],
                'cloud_quote': row[f'{aspect}_quote_cloud'],
                'local_AE': row[f'{aspect}_AE_local'],
                'cloud_AE': row[f'{aspect}_AE_cloud'],
                'AE': row[f'{aspect}_AE_{model}']
            })

df_errors = pd.DataFrame(error_results)

# 8. Distribution of Absolute Errors
plt.figure(figsize=(10, 5))

sns.boxplot(
    data=df_errors,
    x='aspect',
    y='AE',
    hue='model'
)

plt.title('Distribution of AI Errors: Local vs. Cloud')
plt.xlabel('Aspect')
plt.ylabel('Absolute Error')
plt.tight_layout()
plt.savefig(ROOT / "results/error_distribution.png", dpi=150)
plt.close()

# 9. Error Autopsy: Top 5 Worst Errors per Model
for model in models:

    worst_mistakes = (
        df_errors[df_errors['model'] == model]
        .dropna(subset=['AE'])
        .sort_values(by='AE', ascending=False)
        .head(5)
    )

    print(f"\n--- ERROR AUTOPSY REPORT: {model.upper()} ---")

    for index, row in worst_mistakes.iterrows():

        print(f"Review ID: {row['review_id']}")
        print(f"Aspect: {row['aspect']}")
        print(f"Review Text: {row['review_text']}")
        print(f"Human Score: {row['human_score']}")
        print(f"Local Score: {row['local_score']}")
        print(f"Cloud Score: {row['cloud_score']}")
        print(f"Local Quote: {row['local_quote']}")
        print(f"Cloud Quote: {row['cloud_quote']}")
        print(f"Local Error: {row['local_AE']:.2f}")
        print(f"Cloud Error: {row['cloud_AE']:.2f}")
        print("-" * 60)

# 10. Calculate Recall for all aspects
recall_results = []

for aspect in aspects:
    for model in models:

        human_col = f'{aspect}_human'
        model_col = f'{aspect}_{model}'

        # Number of aspects identified by the human
        total_labels = df_merged[human_col].notna().sum()

        # Number of correctly detected aspects
        total_predictions = (
            df_merged[human_col].notna() &
            df_merged[model_col].notna()
        ).sum()

        # Calculate Recall
        if total_labels > 0:
            recall = total_predictions / total_labels
        else:
            recall = np.nan

        recall_results.append({
            'aspect': aspect,
            'model': model,
            'total_labels': total_labels,
            'detected_aspects': total_predictions,
            'missed_aspects': total_labels - total_predictions,
            'recall': recall
        })

df_recall = pd.DataFrame(recall_results)

print("\n--- RECALL RESULTS ---")
print(df_recall.round(4).to_string(index=False))

# 11. Visualize Recall
plt.figure(figsize=(10, 5))

sns.barplot(
    data=df_recall,
    x='aspect',
    y='recall',
    hue='model'
)

plt.title('Recall: Local vs. Cloud')
plt.xlabel('Aspect')
plt.ylabel('Recall')
plt.ylim(0, 1)
plt.tight_layout()
plt.savefig(ROOT / "results/recall.png", dpi=150)
plt.close()

# 12. Combine all evaluation metrics
df_evaluation = pd.merge(
    df_metrics,
    df_recall,
    on=['aspect', 'model']
)

print("\n--- FINAL EVALUATION ---")
print(df_evaluation.round(4).to_string(index=False))

# 13. Average metrics across all five aspects
df_summary = df_evaluation.groupby('model')[
    ['MAE', 'std_dev', 'recall']
].mean()

print("\n--- MODEL COMPARISON ---")
print(df_summary.round(4))

# 14. Export evaluation results
df_merged.to_csv(
    ROOT / 'results/merged_reviews.csv',
    index=False
)

df_evaluation.to_csv(
    ROOT / 'results/evaluation_metrics.csv',
    index=False
)

df_summary.to_csv(
    ROOT / 'results/evaluation_summary.csv',
    index=True
)
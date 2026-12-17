from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
import ollama
import pandas as pd
import time
from pydantic import BaseModel, Field
import json
from typing import Literal

# Load restaurant review dataset


# Define the structure for a single aspect
class AspectScore(BaseModel):
    score: Literal[-1.0, -0.5, 0.0, 0.5, 1.0] | None = None
    quote: str | None = None

# Define the overall structure we expect the model to return
class ReviewAnalysis(BaseModel):
    ambience: AspectScore = AspectScore()
    value: AspectScore = AspectScore()
    service: AspectScore = AspectScore()
    food_quality: AspectScore = AspectScore()
    overall: AspectScore = AspectScore()


# We dynamically inject the schema into the prompt
schema_instructions = ReviewAnalysis.model_json_schema()

SYSTEM_PROMPT = f"""
You are an expert in aspect-based sentiment analysis
of restaurant reviews.

TASK:
Analyse the entire review and assign a sentiment score
and an exact supporting quote to each category.

CATEGORIES:
- Ambience: Atmosphere, decor, noise, cleanliness and seating.
- Value: Prices, affordability and value for money.
- Service: Staff, friendliness, waiting times and order accuracy.
- Food Quality: Taste, freshness, preparation, texture and presentation.
- Overall: General sentiment of the entire restaurant experience.

SENTIMENT SCALE:
-1.0 = Strong Negative
-0.5 = Negative
 0.0 = Neutral or balanced mixed sentiment
 0.5 = Positive
 1.0 = Strong Positive
 null = Not mentioned

RULES:
- Analyse each category independently.
- If a category is not mentioned, return null for score and quote.
- Overall is mandatory: always provide a score and quote
  for every non-empty review.
- Overall reflects the entire review, not an average of aspect scores.
- Factual descriptions are neutral, not negative.
- Strong scores require strong evidence.
- Quotes must be exact excerpts from the original review
  and support both the category and the assigned score.
- Never invent, modify or translate quotes.

EXAMPLES:
"The atmosphere was lovely."
Ambience: 0.5

"The meal was overpriced."
Value: -0.5

"We waited 30 minutes to order."
Service: -0.5
Value: null

"The waiter was extremely rude."
Service: -1.0

"The sandwich was soggy and fell apart."
Food Quality: -0.5

"The burger contained beef, onions and cheese."
Food Quality: 0.0
Ambience: null

"The food was absolutely delicious."
Food Quality: 1.0

"The bread became soggy and fell apart."
Food Quality: -0.5

"The food was good, but the service was equally disappointing."
Food Quality: 0.5
Service: -0.5
Overall: 0.0

"I really enjoyed the experience."
Overall: 0.5

"I absolutely loved everything and will definitely return."
Overall: 1.0

OUTPUT:
Return all five categories as valid JSON.
Never omit Overall.
Use only the defined scores.
Follow this JSON schema exactly:

{json.dumps(schema_instructions, indent=2)}
"""


def analyse_review_local(review_text, review_id, retries=3):
    """
    Gets the raw ollama response. Retries on failure.
    Returns None only after all retries fail.
    """
    for attempt in range(retries):
        try:
            response = ollama.chat(
                model='llama3.2',
                messages=[
                    {'role': 'system', 'content': SYSTEM_PROMPT},
                    {'role': 'user', 'content': review_text}
                ],
                format=ReviewAnalysis.model_json_schema(),
                options={'temperature': 0}
            )

            # Convert the ChatResponse object to a standard dictionary
            if hasattr(response, 'model_dump'):
                return response.model_dump()
            else:
                return dict(response)

        except Exception as e:
            print(f"Attempt {attempt + 1} failed: {e}")
            if attempt < retries - 1:
                time.sleep(1)
            else:
                print(f"All {retries} attempts failed for review {review_id}.")
                return None


# Define the expected structure for our technical metadata
class OllamaMetadata(BaseModel):
    # We map the raw Ollama keys to our preferred DataFrame column names
    model_name: str | None = Field(default=None, alias="model")
    created_at: str | None = None
    total_duration_ns: int | None = Field(default=None, alias="total_duration")
    load_duration_ns: int | None = Field(default=None, alias="load_duration")
    prompt_eval_duration_ns: int | None = Field(default=None, alias="prompt_eval_duration")
    generation_duration_ns: int | None = Field(default=None, alias="eval_duration")
    input_token_count: int | None = Field(default=None, alias="prompt_eval_count")
    output_token_count: int | None = Field(default=None, alias="eval_count")


def parse_metadata(response, review_id):
    """
    Extracts technical metadata using Pydantic.
    Returns a structure with None values if keys are missing.
    """
    # 1. Instantly create an empty fallback structure
    fallback_data = OllamaMetadata().model_dump()
    fallback_data["review_id"] = review_id

    if response is None:
        return fallback_data

    try:
        # 2. Validate the dictionary returned by Ollama.
        # Pydantic automatically handles the aliases (renaming keys)!
        validated_meta = OllamaMetadata.model_validate(response)

        # 3. Convert back to dict and append the ID
        final_dict = validated_meta.model_dump()
        final_dict["review_id"] = review_id

        return final_dict

    except Exception as e:
        print(f"Error parsing metadata for {review_id}: {e}")
        return fallback_data


def parse_sentiment(response, review_id):
    """
    Extracts the aspect scores using Pydantic validation.
    Returns a consistent structure with None values if parsing fails.
    """
    # 1. Let Pydantic instantly create our empty fallback structure
    fallback_data = ReviewAnalysis().model_dump()
    fallback_data["review_id"] = review_id

    if response is None:
        return fallback_data

    try:
        message = response.get('message', {})
        content_str = message.get('content', '{}')

        # 2. Validate the JSON string directly against our Pydantic model
        validated_data = ReviewAnalysis.model_validate_json(content_str)

        # 3. Convert back to dict and append the ID
        final_dict = validated_data.model_dump()
        final_dict["review_id"] = review_id

        return final_dict

    except Exception as e:
        # Pydantic will raise a ValidationError if the output is malformed
        print(f"Error parsing sentiment for review {review_id}: {e}")
        return fallback_data


def process_restaurant_reviews(df):
    sentiment_records = []
    metadata_records = []

    for index, row in df.iterrows():
        r_id = row['review_id']
        text = row['text']

        # 1. Get raw response
        raw_response = analyse_review_local(text, r_id)

        # 2. Extract Data
        sentiment_data = parse_sentiment(raw_response, r_id)
        meta_data = parse_metadata(raw_response, r_id)

        sentiment_records.append(sentiment_data)
        metadata_records.append(meta_data)

    # --- Create DataFrames ---
    df_aspects = pd.json_normalize(sentiment_records, sep='_')
    if not df_aspects.empty:
        df_aspects = df_aspects.set_index('review_id')

    df_metadata = pd.DataFrame(metadata_records)
    if not df_metadata.empty:
        df_metadata = df_metadata.set_index('review_id')

    return df_aspects, df_metadata


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(args.input)
    ollama_aspects, ollama_metadata = process_restaurant_reviews(df)

    ollama_aspects.to_csv(args.output / "ollama_aspects.csv", index=True)
    ollama_metadata.to_csv(args.output / "ollama_metadata.csv", index=True)
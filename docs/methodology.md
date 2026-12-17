# Methodology and publication notes

The three supplied Python scripts are retained with portable paths and headless chart exports. The local inference script accepts explicit input and output paths. The evaluation script supplies empty text/quote fields when those fields are absent from the public dataset; error ranking remains available, but qualitative error autopsy requires authorized original text and quotes.

Review IDs are replaced consistently with sequential IDs. User IDs, business IDs, original review text and evidence quotes are excluded. Human scores, model scores, star ratings and operational metadata are retained. The source sample and original Apple Pages report are not included. The report's full text was not independently extracted; this documentation is based on the Python scripts and CSVs.

The operational script preserves the original hypothetical price inputs and provider labels for traceability. These are not verified prices or model availability claims. Its estimated $23.00 cloud bill for 50,000 reviews is conditional on those inputs. The estimated 68.37 hours saved includes the script's assumed 0.2-second cloud wait per review.

Both evaluation scripts were executed successfully against the public-oriented snapshots. Local inference was not executed against a live Ollama service. No live cloud request was made.

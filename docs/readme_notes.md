# Notes to include in the README

## Prompt enhancer (router) design
- Receives the 20 product **names** from the Products sheet (not specs), the last few turns, and the latest
  message. Returns a structured decision: `intent`, `standalone_question`, `ambiguous_term`.
- Ambiguity candidates are computed in code from the catalog (product name, plus the datasheet's
  "Compute Module Families" row for modules and kits), so the clarifying question can only list real products.
- Replies for non-product intents are fixed text, so a decline can never drift into doing the task.
- Fails open: if the enhancer errors, the message is treated as a product question.

## Scaling: the enhancer's product list
- Today all 20 product names (~200 words) go into the enhancer prompt. With thousands of products that list
  would not fit in the prompt. Scalable version: run the hybrid search on the message first and give the
  enhancer only the top ~20 matching names. Same logic, pre-filtered.

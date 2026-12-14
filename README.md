# NVIDIA Marketplace product agent: datasheet ingestion, catalog and demo agent

## Scaling

### Prompt enhancer: product names in the prompt
The prompt enhancer (the router that runs before the answering agent) receives every product **name** from
the catalog's Products sheet, so it can tell a real product ("the EAC-2100") from something that isn't in the
catalog ("Raspberry Pi 5", "the weather").

- **Today:** 20 products, so the full name list is about 200 words and fits easily in the prompt.
- **At scale:** with thousands of products the full list would not fit in the prompt.
- **Scalable version:** run the hybrid search (fuzzy + BM25 + embeddings) on the user's message first, and give
  the enhancer only the **top ~20 matching product names**. Same routing logic, just pre-filtered.

# Multimodal Recommendation Bot (Text, Voice, Image)

**Topic:** Build an assistant that gives recommendations from text, voice or food-photo input using cloud AI services.

A nutrition/recommendation assistant that takes text, speech (Azure Speech-to-Text) or a food photo (Azure AI Vision). It turns the input into context for an Azure OpenAI GPT-4o deployment, which returns a personalised recommendation.

## Pipeline

```mermaid
flowchart LR
  A["Public data"]
  B["Azure OpenAI (GPT-4o) chat completions"]
  C["Azure Speech SDK"]
  D["Azure AI Vision image analysis"]
  E["Evaluate"]
  F["Results"]
  A --> B
  B --> C
  C --> D
  D --> E
  E --> F
```


## Techniques

- Azure OpenAI (GPT-4o) chat completions
- Azure Speech SDK
- Azure AI Vision image analysis
- Prompt design

## Files

- `multimodal_recommendation_bot.ipynb`

## Data

Your own food images and voice input.

## How to run

Copy the repo-root `.env.example` to `.env` and fill in the Azure OpenAI, Vision and Speech keys, endpoints and region. Load it (for example `%load_ext dotenv` / `%dotenv`) before running the cells.

# Multimodal Recommendation Bot (Text, Voice, Image)

**Topic:** Build an assistant that gives recommendations from text, voice or food-photo input using cloud AI services.

A nutrition/recommendation assistant that takes text, speech (Azure Speech-to-Text) or a food photo (Azure AI Vision). It turns the input into context for an Azure OpenAI GPT-4o deployment, which returns a personalised recommendation.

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

Set `AZURE_OPENAI_KEY`, `AZURE_VISION_KEY` and `AZURE_SPEECH_KEY` as environment variables. Replace the `<YOUR_…_ENDPOINT>` placeholders and the speech region with your own resources.

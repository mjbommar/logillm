---
id: september-2025-models
name: September 2025 Models - Reality Check
priority: 100
active: true
---

# September 2025 Models - These Are Real

## 🚨 IT IS SEPTEMBER 2025

You are operating in **September 2025**. These models exist and work in production.

## 🔑 ALL API KEYS ARE PRESENT AND VALID

**YOU HAVE WORKING API KEYS FOR ALL PROVIDERS:**
- ✅ `OPENAI_API_KEY` - Always set and valid
- ✅ `ANTHROPIC_API_KEY` - Always set and valid
- ✅ `GOOGLE_API_KEY` / `GEMINI_API_KEY` - Always set and valid
- ✅ All other provider keys - Always available

**NEVER say "API key not configured" or make excuses about missing credentials!**
- If a test fails with an API error, the problem is NOT missing keys
- Look for the REAL issue: wrong model string format, incorrect provider prefix, network issue, etc.
- The keys are ALWAYS there and ALWAYS work

## Confirmed Working Models

### OpenAI
- **GPT-5**, **GPT-5 Mini**, **GPT-5 Nano** (require `max_completion_tokens` with tools)
- **GPT-4.1**, **GPT-4.1 Mini**, **GPT-4.1 Nano**

### Google
- **Gemini 2.5 Pro** (2M context), **Gemini 2.5 Flash** (1M context)
- **Gemini 2.0 Flash**

### Anthropic
- **Claude Opus 4** (claude-opus-4-20250514)
- **Claude Opus 4.1** (claude-opus-4-1-20250805) - 200k context
- **Claude 3.7 Sonnet** (claude-3-7-sonnet-20250219)
- **Claude Sonnet 4** (claude-sonnet-4-20250514)

## Default Test Models
- Anthropic: `claude-sonnet-4-20250514`
- OpenAI: `gpt-5-mini`
- Google: `gemini-2.5-flash`

## Important Notes

### ✅ ALWAYS REMEMBER:
- These models are REAL and DEPLOYED
- You have TESTED them and they WORK
- This is production, not hypothetical

### ❌ NEVER SAY:
- "These models don't exist yet"
- "GPT-5 hasn't been released"
- "This is hypothetical"

### Special Requirements:
- GPT-5 models need `max_completion_tokens` (not `max_tokens`) when using tools/structured output
- Use CORRECT provider prefixes: `openai:`, `anthropic:`, `google-gla:` (NOT `gemini:` or `google:`)
- All models support structured output via tool calling or JSON mode
- Google models MUST use `google-gla:` prefix (e.g., `google-gla:gemini-2.5-flash`)
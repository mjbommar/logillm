# Documentation Style Guide

This guide establishes consistent patterns for LogiLLM documentation. Follow these standards when writing or updating docs.

## Core Principles

1. **Clarity over cleverness** — Write for practitioners who need to ship code
2. **Show, then tell** — Lead with runnable examples, explain after
3. **Progressive disclosure** — Start simple, layer complexity
4. **Consistency everywhere** — Same patterns across all docs

## Document Structure

### Required Sections (in order)

```markdown
# Title — Context (if needed)

Opening paragraph: what this page covers in 1-2 sentences. Be direct.

Prerequisites (if any)
```bash
pip install logillm[openai]
export OPENAI_API_KEY=sk-...
```

## Main Content

[Your content here with subsections as needed]

## Tips (optional)
- Practical advice
- Common pitfalls

## Examples
- `examples/category/specific_file.py`
- `examples/category/another_file.py`

## Next Steps
- Read [Next Topic](../path/to/next.md) for...
- Explore [Related Topic](../path/to/related.md) to understand...

## Links
- Previous: [Previous Topic](../path/to/previous.md)
- Next: [Next Topic](../path/to/next.md)
```

## Code Snippets

### Always specify language

```python
# ✅ Good - language specified
import asyncio
from logillm.core.predict import Predict
```

```
# ❌ Bad - no language hint
import asyncio
from logillm.core.predict import Predict
```

### Keep examples runnable

```python
# ✅ Good - complete, runnable
import asyncio
from logillm.core.predict import Predict
from logillm.providers import create_provider, register_provider


async def main():
    provider = create_provider("openai", model="gpt-4.1-nano")
    register_provider(provider, set_default=True)
    
    analyzer = Predict("text -> sentiment: str")
    result = await analyzer(text="Great product!")
    print(result.sentiment)


if __name__ == "__main__":
    asyncio.run(main())
```

```python
# ❌ Bad - incomplete fragment
analyzer = Predict("text -> sentiment: str")
result = await analyzer(text="Great product!")
```

### Show output when helpful

```python
result = await analyzer(text="Great product!")
print(result.sentiment)
# Output: positive
```

## Cross-References

### Internal links

Use relative paths from current location:

```markdown
✅ See [Signatures](../core-concepts/signatures.md) for details
✅ Previous: [Installation](./installation.md)
❌ See signatures.md  # Too vague
❌ See /docs/core-concepts/signatures.md  # Absolute path
```

### Code references

When referencing source code:

```markdown
✅ Implementation: `logillm/core/predict.py:42`
✅ See class: `logillm.core.predict.Predict`
❌ See predict.py  # No path context
```

### Example references

```markdown
✅ Example: `examples/getting_started/01_quickstart_single.py`
✅ Run: `python examples/optimization/01_tune_prompt_templates.py`
❌ See the quickstart example  # Too vague
```

## Headers & Sections

### Capitalization

Use title case for main headers, sentence case for subsections:

```markdown
✅ # Core Concepts
✅ ## String syntax
✅ ## Class-based signatures

❌ # core concepts
❌ ## String Syntax
```

### Hierarchy

Never skip levels:

```markdown
✅ Correct hierarchy:
# Main Topic
## Subtopic
### Detail
#### Fine detail

❌ Skipping levels:
# Main Topic
#### Random detail
```

## Tables

### Reference tables

```markdown
| Class | Purpose | Path | Example |
|---|---|---|---|
| `Predict` | Structured generation | `logillm/core/predict.py` | `examples/getting_started/01_quickstart_single.py` |
| `ChainOfThought` | Step-by-step reasoning | `logillm/core/predict.py` | `examples/getting_started/06_chain_of_thought.py` |
```

### Comparison tables

```markdown
| Feature | String syntax | Class-based |
|---|---|---|
| Single output | `"text -> sentiment: str"` | field on subclass |
| Multiple outputs | `"text -> a: str, b: int"` | multiple `OutputField`s |
```

## Diagrams

Use mermaid for architecture and flow:

```markdown
```mermaid
flowchart LR
    Input --> Module
    Module --> Provider
    Provider --> Output
```⁣⁣⁣  # Note: backticks shown for clarity
```

Use diagrams when:
- Showing data flow
- Illustrating architecture
- Explaining optimization loops
- Clarifying multi-step processes

## Special Formatting

### Important notes

```markdown
**Important:** Always set OPENAI_API_KEY before running examples.
```

### Tips

```markdown
💡 **Tip:** Use `debug=True` to inspect prompts and responses.
```

### Warnings

```markdown
⚠️ **Warning:** This will make real API calls and incur costs.
```

### File paths

```markdown
- Source: `logillm/core/predict.py`
- Example: `examples/getting_started/quickstart.py`
- Config: `~/.logillm/config.yaml`
```

## Writing Checklist

Before submitting documentation:

### Structure
- [ ] Has clear opening paragraph stating what page covers
- [ ] Prerequisites listed if needed (pip install, env vars)
- [ ] Examples section with specific file paths
- [ ] Next Steps or Links section for navigation
- [ ] Previous/Next links at bottom

### Code
- [ ] All code blocks have language specified
- [ ] Examples are complete and runnable
- [ ] Import statements included
- [ ] Output shown where helpful
- [ ] File paths use backticks

### Cross-references
- [ ] Internal links use relative paths
- [ ] Source code references include full path
- [ ] Example references use full path from repo root
- [ ] All links tested and working

### Formatting
- [ ] Headers follow capitalization rules
- [ ] No skipped header levels
- [ ] Tables have clear headers
- [ ] Special terms in backticks
- [ ] Consistent use of bold for emphasis

### Content
- [ ] Focuses on practical usage
- [ ] Avoids unnecessary theory
- [ ] Includes common pitfalls
- [ ] Progressive complexity

## Common Patterns

### Introducing a module

```markdown
# ModuleName

ModuleName handles [specific task] by [key approach]. Use it when you need [use case].

Minimal example
```python
[Complete runnable code]
```⁣

How it works
- Point 1: Brief explanation
- Point 2: Brief explanation

[Rest of content]
```

### Documenting an optimization strategy

```markdown
# Strategy Name

This optimizer [what it does] by [how it works]. Best for [use cases].

When to use
- Scenario 1
- Scenario 2

Configuration
```python
[Configuration example]
```⁣

Example
```python
[Complete example]
```⁣

Results you can expect
[Brief description of typical outcomes]
```

## File Naming

- Use kebab-case: `getting-started.md`, not `getting_started.md`
- Be specific: `optimization-strategies.md`, not `strategies.md`
- Match section structure: `core-concepts/signatures.md`

## Example Documentation Rubric

Rate each document on these criteria (1-5 scale):

### Clarity (Weight: 30%)
- [ ] Clear purpose stated upfront
- [ ] Logical flow from simple to complex
- [ ] Unambiguous explanations

### Completeness (Weight: 25%)
- [ ] All required sections present
- [ ] Runnable code examples
- [ ] Navigation links working

### Consistency (Weight: 25%)
- [ ] Follows style guide patterns
- [ ] Matches other docs in same category
- [ ] Uniform formatting

### Practicality (Weight: 20%)
- [ ] Solves real problems
- [ ] Examples reflect actual usage
- [ ] Tips address common issues

**Target score: 4+ average across all criteria**

## Quick Reference Card

```
Headers:        # Title, ## Section, ### Subsection
Code:           ```python ... ```
Paths:          `logillm/core/module.py`
Examples:       `examples/category/file.py`
Links:          [Text](../relative/path.md)
Bold:           **Important**
Tips:           💡 **Tip:** ...
Warnings:       ⚠️ **Warning:** ...
Tables:         | Header | Header |
API refs:       `ClassName.method_name`
```
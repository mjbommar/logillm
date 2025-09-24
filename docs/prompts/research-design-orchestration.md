# Research and Design Orchestration Guide

## Purpose
This document provides step-by-step instructions for researching any technical domain across multiple codebases and synthesizing the findings into comprehensive design documents. Use this guide when creating requirements and designs for components like configuration management, logging systems, exception handling, module architectures, or any other technical aspect.

## Prerequisites

### Required Sub-Agents
Ensure these agents exist in `.claude/agents/`:
- `reference-research-agent` - Researches specific technical domains in individual codebases
- `requirement-design-agent` - Synthesizes research into design documents

### Codebase Structure
```
project/
├── reference/
│   ├── dspy/         # Reference implementation
│   └── pydantic-ai/  # Another reference (if applicable)
├── old/
│   ├── v1/          # Historical versions
│   ├── v2/
│   ├── v3/
│   └── v4/
└── docs/
    └── design/      # Where design documents go
```

## Orchestration Workflow

### Step 1: Define Research Scope

Before starting, clearly define:
1. **Technical Domain**: What aspect to research (e.g., "configuration management", "logging patterns", "exception hierarchy")
2. **Codebases to Analyze**: Which versions/references to include
3. **Output Document**: Where to save the final design (e.g., `docs/design/01-configuration.md`)
4. **Design Constraints**: Any specific principles or requirements to follow

### Step 2: Create Task List

Use TodoWrite to track your research tasks:

```markdown
Create todos for:
1. Research [domain] in DSPy
2. Research [domain] in old/v1
3. Research [domain] in old/v2
4. Research [domain] in old/v3
5. Research [domain] in old/v4
6. Synthesize findings into design document
```

### Step 2.5: Pre-flight Checks

Before launching agents, verify:
- [ ] All codebase paths exist (`ls reference/dspy old/v*`)
- [ ] Domain is clearly defined with searchable keywords
- [ ] Expected patterns documented (e.g., for logging: callbacks, JSONL, handlers)

### Step 3: Launch Parallel Research Agents

Execute all research agents IN PARALLEL for maximum efficiency. Mark all research todos as "in_progress" simultaneously.

**Note**: Keep agent prompts concise - the sub-agents already have detailed methodologies.

#### Master Prompt Template for Parallel Research:

```markdown
Launch parallel sub-agents to comprehensively research [TECHNICAL DOMAIN] across all versions:

<Task name="Research DSPy [domain]" subagent_type="general-purpose">
Use the reference-research-agent to analyze [TECHNICAL DOMAIN].

Parameters:
- Technical domain: "[TECHNICAL DOMAIN]"
- Codebase location: "reference/dspy/"
- Version context: "Reference implementation - mature framework that inspired LogiLLM"

Additional hints: [DOMAIN-SPECIFIC PATTERNS TO LOOK FOR]
</Task>

<Task name="Research v1 [domain]" subagent_type="general-purpose">
Use the reference-research-agent to analyze [TECHNICAL DOMAIN].

Parameters:
- Technical domain: "[TECHNICAL DOMAIN]"
- Codebase location: "old/v1/"
- Version context: "Early prototype - may have minimal implementation"

Note: Document even concepts/documentation without implementation.
</Task>

<Task name="Research v2 [domain]" subagent_type="general-purpose">
Use the reference-research-agent to analyze [TECHNICAL DOMAIN].

Parameters:
- Technical domain: "[TECHNICAL DOMAIN]"
- Codebase location: "old/v2/"
- Version context: "Core architecture established - significant evolution from v1"
</Task>

<Task name="Research v3 [domain]" subagent_type="general-purpose">
Use the reference-research-agent to analyze [TECHNICAL DOMAIN].

Parameters:
- Technical domain: "[TECHNICAL DOMAIN]"
- Codebase location: "old/v3/"
- Version context: "Refinement version - optimization and enhancement of v2"
</Task>

<Task name="Research v4 [domain]" subagent_type="general-purpose">
Use the reference-research-agent to analyze [TECHNICAL DOMAIN].

Parameters:
- Technical domain: "[TECHNICAL DOMAIN]"
- Codebase location: "old/v4/"
- Version context: "Most complete version - production-ready implementation"

Note: Most thorough analysis needed here.
</Task>
```

### Step 4: Collect Research Findings

After all parallel agents complete:
1. Review each agent's output for completeness
2. Note any gaps that need follow-up research
3. Handle incomplete research:
   - If an agent times out or fails, note what was found
   - Missing information is also valuable (shows what wasn't implemented)
   - Consider running targeted follow-up if critical info is missing
4. Extract key patterns from each version
5. Update todos to mark research tasks as completed

### Step 5: Synthesize into Design Document

#### Pre-Synthesis Checklist:
```bash
# IMPORTANT: Check existing design documents to determine next number
ls -la docs/design/*.md | grep -E '^[0-9]{2}-'
# Use the next sequential number for your document
```

#### Synthesis Prompt Template:

```markdown
Now synthesize all research findings into a comprehensive design document.

Update todo: Mark "Synthesize findings into design document" as in_progress.

CRITICAL: First check existing design documents to determine the correct number:
ls docs/design/*.md

Use the requirement-design-agent to create the design:

Technical Domain: "[TECHNICAL DOMAIN]"
Target Version: "LogiLLM v5"
Output Path: "docs/design/[NEXT_NUMBER]-[domain-name].md"

Design Constraints:
1. Must use modern Python (3.10+) with type hints
2. Must integrate with Pydantic AI architecture
3. Must maintain LogiLLM's minimal dependency philosophy
4. Must be production-ready with proper error handling
5. Must support async operations where applicable

Research Findings Summary:
- DSPy: [Summarize key findings from DSPy research]
- v1: [Summarize key findings from v1 research]
- v2: [Summarize key findings from v2 research]
- v3: [Summarize key findings from v3 research]
- v4: [Summarize key findings from v4 research]

Key Patterns to Consider:
- What worked well across versions
- Evolution patterns that show learning
- Problems that were solved effectively
- Gaps that still need addressing

Create a complete requirements and design document that:
1. Synthesizes the best patterns from all versions
2. Addresses weaknesses identified in research
3. Provides clear, implementable specifications
4. Includes phased implementation plan
5. Defines testing and migration strategies
```

### Step 6: Quality Verification

#### File Naming Verification
- [ ] **Correct Numbering**: Document uses next sequential number (check with `ls docs/design/*.md`)
- [ ] **Consistent Format**: Filename follows pattern `XX-domain-name.md` (two digits, hyphenated)
- [ ] **No Conflicts**: No duplicate numbers with existing documents

After synthesis, verify the design document includes:

- [ ] **Requirements Section**
  - [ ] Functional requirements (FR-X.Y format)
  - [ ] Non-functional requirements (NFR-X.Y format)
  - [ ] Clear constraints and assumptions

- [ ] **Design Section**
  - [ ] Architecture overview with diagrams
  - [ ] Component specifications
  - [ ] API design with examples
  - [ ] Key design patterns with justification

- [ ] **Implementation Plan**
  - [ ] Phased approach with clear milestones
  - [ ] Testing strategy
  - [ ] Migration considerations

- [ ] **Traceability**
  - [ ] Design decisions traced to research findings
  - [ ] Requirements justified by identified needs
  - [ ] Trade-offs explicitly documented

### Step 7: Finalize Documentation

1. Update all todos to completed
2. Save the design document
3. Create any supplementary documents if needed
4. Update project README if adding new design docs

## Domain-Specific Prompt Examples

### Configuration Management
```markdown
Technical Domain: "configuration management"
Common Patterns: Settings classes, environment variables, config files (.yaml, .json, .toml), validation
Keywords: config, settings, params, environment, hyperparameter, profile, defaults
Key Questions: How are configs loaded? Validated? Updated at runtime? Persisted?
```

### Logging and Observability
```markdown
Technical Domain: "logging and observability patterns"
Common Patterns: Callbacks, event systems, JSONL logging, handlers, formatters, trace storage
Keywords: log, debug, trace, callback, event, handler, formatter, jsonl, monitor
Key Questions: How is logging configured? Performance impact? Structured data? Integration?
```

### Exception and Error Hierarchy
```markdown
Technical Domain: "exception and error handling"
Common Patterns: Exception hierarchies, error codes, retry logic, fallbacks, error context
Keywords: exception, error, raise, catch, try, except, retry, fallback, handle
Key Questions: Exception hierarchy? Error propagation? User vs system errors? Recovery?
```

### Module and Component System
```markdown
Technical Domain: "module and component architecture"
Focus: Base classes, composition, lifecycle, dependency injection, plugin systems
Key Questions: How do modules compose? Initialization? Configuration? Extension points?
```

### Provider Integration
```markdown
Technical Domain: "provider integration patterns"
Focus: Provider abstraction, configuration, capabilities, fallbacks, testing
Key Questions: How are providers abstracted? Configured? Swapped? Mocked for testing?
```

### Optimization Framework
```markdown
Technical Domain: "optimization framework"
Focus: Optimizers, strategies, metrics, evaluation, parameter search, result tracking
Key Questions: Optimization strategies? Metric definitions? Result persistence? Parallelization?
```

## Best Practices

### 1. Parallel Execution
- Always run research agents in parallel for efficiency
- Use single message with multiple Task invocations
- Monitor all agents' progress simultaneously

### 2. Comprehensive Research
- Don't skip versions even if they seem minimal
- Early versions often reveal important design evolution
- Reference implementations provide industry best practices

### 3. Evidence-Based Design
- Every design decision should trace to research findings
- Document why certain patterns were chosen or rejected
- Include specific file references from research

### 4. Iterative Refinement
- Review research findings before synthesis
- Run follow-up research if gaps are identified
- Iterate on design if new insights emerge

### 5. Consistency
- Use consistent terminology across all documents
- Follow the same document structure for all designs
- Maintain similar level of detail across components

## Troubleshooting

### Issue: Research Agent Finds Limited Information
**Solution**: This is normal for early versions. Document what's missing as this shows evolution. The absence of something is also valuable information.

### Issue: Conflicting Patterns Across Versions
**Solution**: Document the conflict and explain which pattern to adopt based on:
- Which solved problems better
- Which is more maintainable
- Which aligns with modern best practices
- Which fits LogiLLM v5 architecture better

### Issue: Synthesis Feels Overwhelming
**Solution**: Break synthesis into stages:
1. First create requirements from identified needs
2. Then design architecture from successful patterns
3. Finally add implementation details and planning

### Issue: Design Document Too Long
**Solution**: Move detailed examples to appendix. Keep main document focused on decisions and specifications. Consider splitting into multiple documents if needed.

## Command Reference

### Quick Copy-Paste Commands

```bash
# Create design directory
mkdir -p docs/design

# List available agents
ls -la .claude/agents/

# Check codebase structure
ls -la reference/ old/
```

### Todo Creation Template
```
Research configuration management in DSPy
Research configuration management in old/v1
Research configuration management in old/v2
Research configuration management in old/v3
Research configuration management in old/v4
Synthesize configuration findings into docs/design/01-configuration.md
```

## Success Checklist

Before considering the research and design complete:

- [ ] All codebases researched thoroughly
- [ ] Research findings reviewed for completeness
- [ ] Patterns identified across versions
- [ ] Requirements comprehensive and testable
- [ ] Design addresses all requirements
- [ ] Implementation plan is realistic
- [ ] Document is self-contained and actionable
- [ ] All todos marked as completed

## Notes

- Execute research agents in parallel for efficiency
- Synthesis requires combining patterns from all versions
- The resulting design document should be comprehensive (~50-150KB of detailed specifications)
- Research findings are valuable even when implementation is minimal
- Missing features are as informative as existing ones

---

**Remember**: The goal is to create design documents that are so comprehensive and clear that any developer could implement the system from them. Be thorough in research and thoughtful in synthesis.
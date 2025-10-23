# Test Specification: Phase 07, Task 004 - Specialized Handlers (Parsing & Extraction)

## Overview
Comprehensive test specification for Specialized Handlers focused on parsing and extraction from structured content: tables (markdown, CSV, ASCII art), code blocks (with language tags, indentation-based), markdown structures (headers, lists, nested content), and mixed content formats.

## Test Categories

### 1. Table Extraction and Parsing Tests

#### Test: Markdown Table Parsing
```python
def test_markdown_table_parsing():
    """Test extraction of data from markdown tables."""
    sig = create_signature("content -> table_data: list[dict]")
    handler = TableHandler(sig)

    markdown_table = """
| Name | Age | City |
|------|-----|------|
| Alice | 30 | New York |
| Bob | 25 | London |
| Charlie | 35 | Tokyo |
"""

    parsed = handler.parse_table_content(markdown_table)

    assert len(parsed["table_data"]) == 3
    assert parsed["table_data"][0]["Name"] == "Alice"
    assert parsed["table_data"][0]["Age"] == "30"
    assert parsed["table_data"][1]["City"] == "London"
```

#### Test: CSV Table Parsing
```python
@pytest.mark.parametrize("csv_content,expected_rows", [
    ("name,age,city\nAlice,30,NYC\nBob,25,LA", 2),
    ("product;price;stock\nLaptop;999.99;5\nMouse;29.99;50", 2),
    ("a,b,c\n1,2,3\n4,5,6\n7,8,9", 3),
])
def test_csv_table_parsing(csv_content, expected_rows):
    """Test parsing of CSV format tables."""
    sig = create_signature("content -> rows: list[dict], headers: list[str]")
    handler = TableHandler(sig)

    parsed = handler.parse_csv_table(csv_content)

    assert len(parsed["rows"]) == expected_rows
    assert len(parsed["headers"]) >= 3
    assert isinstance(parsed["rows"][0], dict)
```

#### Test: ASCII Art Table Parsing
```python
def test_ascii_art_table_parsing():
    """Test extraction from ASCII art tables."""
    sig = create_signature("content -> table_data: list[dict]")
    handler = TableHandler(sig)

    ascii_table = """
+----------+-----+----------+
| Name     | Age | City     |
+----------+-----+----------+
| Alice    | 30  | New York |
| Bob      | 25  | London   |
| Charlie  | 35  | Tokyo    |
+----------+-----+----------+
"""

    parsed = handler.parse_ascii_table(ascii_table)

    assert len(parsed["table_data"]) == 3
    assert parsed["table_data"][0]["Name"].strip() == "Alice"
    assert parsed["table_data"][2]["Age"].strip() == "35"
```

#### Test: Table with Complex Data Types
```python
def test_table_complex_data_types():
    """Test table parsing with various data types."""
    sig = create_signature("content -> products: list[dict]")
    handler = TableHandler(sig)

    complex_table = """
| Product | Price | In Stock | Tags |
|---------|-------|----------|------|
| Laptop | $999.99 | Yes | electronics, computers |
| Book | $19.99 | No | education, fiction |
| Mouse | $29.99 | Yes | electronics, accessories |
"""

    parsed = handler.parse_table_content(complex_table, type_inference=True)

    assert parsed["products"][0]["Price"] == 999.99  # Float conversion
    assert parsed["products"][0]["In Stock"] is True  # Boolean conversion
    assert isinstance(parsed["products"][0]["Tags"], list)  # List parsing
```

#### Test: Malformed Table Handling
```python
def test_malformed_table_handling():
    """Test handling of malformed or inconsistent tables."""
    sig = create_signature("content -> data: list[dict], errors: list[str]")
    handler = TableHandler(sig)

    malformed_tables = [
        # Missing cells
        "| A | B |\n|---|---|\n| 1 |\n| 2 | 3 |",

        # Inconsistent separators
        "A,B,C\n1|2|3\n4,5,6",

        # Malformed markdown
        "| A | B\n|---|--\n| 1 | 2 |"
    ]

    for table in malformed_tables:
        parsed = handler.parse_table_content(table, strict=False)
        assert "data" in parsed
        assert "errors" in parsed
        assert len(parsed["errors"]) > 0  # Should report issues
```

#### Test: Table Metadata Extraction
```python
def test_table_metadata_extraction():
    """Test extraction of table metadata and structure."""
    sig = create_signature("content -> metadata: dict, data: list[dict]")
    handler = TableHandler(sig)

    table_with_caption = """
Table 1: Sales Data Q3 2023

| Month | Revenue | Units |
|-------|---------|-------|
| July | $10,000 | 100 |
| August | $12,000 | 120 |
| September | $15,000 | 150 |

Source: Sales Department
"""

    parsed = handler.parse_table_with_metadata(table_with_caption)

    assert parsed["metadata"]["caption"] == "Sales Data Q3 2023"
    assert parsed["metadata"]["table_number"] == 1
    assert "Source" in parsed["metadata"]
    assert len(parsed["data"]) == 3
```

### 2. Code Block Identification and Extraction Tests

#### Test: Language-Tagged Code Block Parsing
```python
@pytest.mark.parametrize("content,expected_lang,expected_lines", [
    ("```python\nprint('hello')\nx = 1\n```", "python", 2),
    ("```javascript\nfunction test() {\n  return true;\n}\n```", "javascript", 3),
    ("```sql\nSELECT * FROM users;\n```", "sql", 1),
    ("```json\n{\"key\": \"value\"}\n```", "json", 1),
])
def test_language_tagged_code_parsing(content, expected_lang, expected_lines):
    """Test parsing of code blocks with language tags."""
    sig = create_signature("content -> code_blocks: list[dict]")
    handler = CodeBlockHandler(sig)

    parsed = handler.parse_code_blocks(content)

    assert len(parsed["code_blocks"]) == 1
    block = parsed["code_blocks"][0]
    assert block["language"] == expected_lang
    assert len(block["code"].strip().split('\n')) == expected_lines
```

#### Test: Multiple Code Blocks Extraction
```python
def test_multiple_code_blocks():
    """Test extraction of multiple code blocks from content."""
    sig = create_signature("content -> code_blocks: list[dict]")
    handler = CodeBlockHandler(sig)

    multi_code_content = """
Here's a Python example:

```python
def greet(name):
    return f"Hello, {name}!"
```

And here's the equivalent in JavaScript:

```javascript
function greet(name) {
    return `Hello, ${name}!`;
}
```

Finally, some SQL:

```sql
SELECT name, greeting
FROM users
WHERE active = true;
```
"""

    parsed = handler.parse_code_blocks(multi_code_content)

    assert len(parsed["code_blocks"]) == 3
    languages = [block["language"] for block in parsed["code_blocks"]]
    assert "python" in languages
    assert "javascript" in languages
    assert "sql" in languages
```

#### Test: Indentation-Based Code Detection
```python
def test_indentation_based_code():
    """Test detection of code blocks based on indentation."""
    sig = create_signature("content -> code_sections: list[dict]")
    handler = CodeBlockHandler(sig)

    indented_content = """
Here's how to do it:

    def example_function():
        x = 1
        y = 2
        return x + y

    # This is also code
    result = example_function()
    print(result)

Back to regular text.
"""

    parsed = handler.detect_indented_code(indented_content)

    assert len(parsed["code_sections"]) >= 1
    code_section = parsed["code_sections"][0]
    assert "def example_function" in code_section["code"]
    assert code_section["indentation_level"] == 4
```

#### Test: Code Block with Syntax Highlighting
```python
def test_code_syntax_analysis():
    """Test syntax analysis and validation of code blocks."""
    sig = create_signature("content -> code_analysis: list[dict]")
    handler = CodeBlockHandler(sig, enable_syntax_check=True)

    code_examples = [
        ("```python\ndef valid_func():\n    return True\n```", True),
        ("```python\ndef invalid_func(\n    return True\n```", False),
        ("```json\n{\"valid\": \"json\"}\n```", True),
        ("```json\n{invalid json}\n```", False),
    ]

    for content, is_valid in code_examples:
        parsed = handler.analyze_code_syntax(content)
        assert parsed["code_analysis"][0]["syntax_valid"] == is_valid
```

#### Test: Code Extraction with Context
```python
def test_code_extraction_with_context():
    """Test code extraction preserving surrounding context."""
    sig = create_signature("content -> code_with_context: list[dict]")
    handler = CodeBlockHandler(sig)

    contextual_content = """
## Database Setup

First, create the table:

```sql
CREATE TABLE users (
    id SERIAL PRIMARY KEY,
    name VARCHAR(100),
    email VARCHAR(255)
);
```

Then insert some data:

```sql
INSERT INTO users (name, email) VALUES
('Alice', 'alice@example.com'),
('Bob', 'bob@example.com');
```
"""

    parsed = handler.parse_code_with_context(contextual_content)

    assert len(parsed["code_with_context"]) == 2
    first_block = parsed["code_with_context"][0]
    assert first_block["preceding_context"] == "First, create the table:"
    assert "CREATE TABLE" in first_block["code"]
```

#### Test: Inline Code Detection
```python
def test_inline_code_detection():
    """Test detection of inline code snippets."""
    sig = create_signature("content -> inline_code: list[str], code_blocks: list[dict]")
    handler = CodeBlockHandler(sig)

    mixed_content = """
Use the `print()` function to output text. You can also use `len(list)`
to get the length. Here's a longer example:

```python
items = ['a', 'b', 'c']
print(f"Length: {len(items)}")
```

The `items` variable contains the data.
"""

    parsed = handler.extract_all_code(mixed_content)

    assert len(parsed["inline_code"]) >= 3  # print(), len(list), items
    assert len(parsed["code_blocks"]) == 1
    assert "print()" in parsed["inline_code"]
```

### 3. Markdown Structure Parsing Tests

#### Test: Header Hierarchy Extraction
```python
def test_header_hierarchy():
    """Test extraction of markdown header hierarchy."""
    sig = create_signature("content -> headers: list[dict]")
    handler = MarkdownHandler(sig)

    markdown_content = """
# Main Title

## Section 1

### Subsection 1.1

Some content here.

### Subsection 1.2

More content.

## Section 2

### Subsection 2.1

#### Sub-subsection 2.1.1

Final content.
"""

    parsed = handler.parse_header_structure(markdown_content)

    headers = parsed["headers"]
    assert len(headers) == 6
    assert headers[0]["level"] == 1
    assert headers[0]["text"] == "Main Title"
    assert headers[1]["level"] == 2
    assert headers[-1]["level"] == 4
```

#### Test: List Structure Parsing
```python
def test_list_structure_parsing():
    """Test parsing of various list structures."""
    sig = create_signature("content -> lists: list[dict]")
    handler = MarkdownHandler(sig)

    list_content = """
## Unordered List

- Item 1
- Item 2
  - Nested item 2.1
  - Nested item 2.2
- Item 3

## Ordered List

1. First item
2. Second item
   a. Sub-item a
   b. Sub-item b
3. Third item

## Mixed List

- Bullet item
  1. Numbered sub-item
  2. Another numbered
- Another bullet
"""

    parsed = handler.parse_list_structures(list_content)

    lists = parsed["lists"]
    assert len(lists) == 3

    # Check unordered list
    unordered = next(l for l in lists if l["type"] == "unordered")
    assert len(unordered["items"]) == 3
    assert len(unordered["items"][1]["nested"]) == 2

    # Check ordered list
    ordered = next(l for l in lists if l["type"] == "ordered")
    assert ordered["items"][1]["text"] == "Second item"
```

#### Test: Link and Reference Extraction
```python
def test_link_extraction():
    """Test extraction of links and references."""
    sig = create_signature("content -> links: list[dict], references: list[dict]")
    handler = MarkdownHandler(sig)

    link_content = """
Visit [OpenAI](https://openai.com) for more information.

You can also check out [this article][1] and [that paper][2].

![Image description](https://example.com/image.png)

[1]: https://example.com/article
[2]: https://example.com/paper.pdf "Research Paper"
"""

    parsed = handler.extract_links_and_references(link_content)

    links = parsed["links"]
    references = parsed["references"]

    assert len(links) >= 3  # Direct links + image
    assert len(references) == 2  # Reference-style links

    openai_link = next(l for l in links if "openai.com" in l["url"])
    assert openai_link["text"] == "OpenAI"
    assert openai_link["type"] == "inline"
```

#### Test: Nested Block Structure
```python
def test_nested_block_structure():
    """Test parsing of nested markdown structures."""
    sig = create_signature("content -> structure: dict")
    handler = MarkdownHandler(sig)

    nested_content = """
# Document Title

## Introduction

This is the introduction with some **bold** and *italic* text.

> This is a blockquote with multiple lines.
> It continues here.

## Main Content

### Code Example

```python
def example():
    return "hello"
```

### Table Data

| Column 1 | Column 2 |
|----------|----------|
| Data 1   | Data 2   |

## Conclusion

Final thoughts here.
"""

    parsed = handler.parse_nested_structure(nested_content)

    structure = parsed["structure"]
    assert structure["type"] == "document"
    assert len(structure["sections"]) == 3  # Introduction, Main Content, Conclusion

    main_section = structure["sections"][1]
    assert len(main_section["subsections"]) == 2  # Code Example, Table Data

    # Check for nested elements
    code_section = main_section["subsections"][0]
    assert code_section["contains_code"] is True
```

#### Test: Markdown Metadata Extraction
```python
def test_markdown_metadata():
    """Test extraction of markdown metadata and front matter."""
    sig = create_signature("content -> metadata: dict, content: str")
    handler = MarkdownHandler(sig)

    markdown_with_frontmatter = """
---
title: "Test Document"
author: "John Doe"
date: "2023-10-01"
tags: ["markdown", "testing"]
---

# Main Content

This is the actual content of the document.
"""

    parsed = handler.parse_markdown_with_metadata(markdown_with_frontmatter)

    metadata = parsed["metadata"]
    assert metadata["title"] == "Test Document"
    assert metadata["author"] == "John Doe"
    assert "markdown" in metadata["tags"]

    content = parsed["content"]
    assert content.startswith("# Main Content")
    assert "---" not in content  # Front matter removed
```

### 4. Mixed Content Format Handling Tests

#### Test: Document with Multiple Formats
```python
def test_mixed_format_document():
    """Test parsing document containing multiple content types."""
    sig = create_signature("content -> sections: list[dict]")
    handler = MixedContentHandler(sig)

    mixed_document = """
# Data Analysis Report

## Overview

This report analyzes the sales data from Q3 2023.

## Raw Data

```csv
month,revenue,units
July,10000,100
August,12000,120
September,15000,150
```

## Analysis Results

| Metric | Value |
|--------|-------|
| Total Revenue | $37,000 |
| Average Units | 123 |
| Growth Rate | 15% |

## Code Implementation

```python
def calculate_growth(data):
    return (data[-1] - data[0]) / data[0] * 100

revenue = [10000, 12000, 15000]
growth = calculate_growth(revenue)
print(f"Growth: {growth:.1f}%")
```

## Conclusions

> The data shows consistent growth throughout Q3.

Key findings:
- Revenue increased 50% quarter-over-quarter
- Unit sales grew steadily
- Growth rate exceeded expectations
"""

    parsed = handler.parse_mixed_content(mixed_document)

    sections = parsed["sections"]
    assert len(sections) >= 5

    # Find sections by content type
    csv_section = next(s for s in sections if s["type"] == "code" and s["language"] == "csv")
    assert "July" in csv_section["content"]

    table_section = next(s for s in sections if s["type"] == "table")
    assert "Total Revenue" in str(table_section["content"])

    python_section = next(s for s in sections if s["type"] == "code" and s["language"] == "python")
    assert "def calculate_growth" in python_section["content"]
```

#### Test: Content Type Detection
```python
def test_content_type_detection():
    """Test automatic detection of content types."""
    sig = create_signature("content -> content_types: list[dict]")
    handler = MixedContentHandler(sig)

    mixed_snippets = [
        ("| A | B |\n|---|---|\n| 1 | 2 |", "table"),
        ("```python\nprint('hello')\n```", "code"),
        ("# Header\n\nParagraph text", "markdown"),
        ("name,age\nAlice,30\nBob,25", "csv"),
        ("> This is a quote\n> Second line", "blockquote"),
    ]

    for content, expected_type in mixed_snippets:
        parsed = handler.detect_content_type(content)
        detected_types = [ct["type"] for ct in parsed["content_types"]]
        assert expected_type in detected_types
```

#### Test: Cross-Reference Resolution
```python
def test_cross_reference_resolution():
    """Test resolution of cross-references between content sections."""
    sig = create_signature("content -> resolved_content: dict")
    handler = MixedContentHandler(sig)

    cross_ref_content = """
# Analysis

See Table 1 for the raw data and Listing 1 for the implementation.

Table 1: Sales Data

| Month | Revenue |
|-------|---------|
| Jan | $1000 |
| Feb | $1200 |

Listing 1: Analysis Code

```python
def analyze_sales(data):
    return sum(data) / len(data)
```

As shown in Table 1, the revenue grew from Figure 1 calculations.
"""

    parsed = handler.resolve_cross_references(cross_ref_content)

    resolved = parsed["resolved_content"]
    assert "cross_references" in resolved

    refs = resolved["cross_references"]
    table_refs = [ref for ref in refs if ref["type"] == "table"]
    code_refs = [ref for ref in refs if ref["type"] == "listing"]

    assert len(table_refs) >= 1
    assert len(code_refs) >= 1
```

#### Test: Content Extraction Prioritization
```python
def test_content_extraction_prioritization():
    """Test prioritization when multiple extraction methods compete."""
    sig = create_signature("content -> extracted: dict, confidence: dict")
    handler = MixedContentHandler(sig)

    ambiguous_content = """
# Data

name|age|city
Alice|30|NYC
Bob|25|LA

This could be parsed as:
1. A table with pipe separators
2. A markdown table without proper formatting
3. Plain text with structured content
"""

    parsed = handler.extract_with_prioritization(ambiguous_content)

    extracted = parsed["extracted"]
    confidence = parsed["confidence"]

    # Should prefer table interpretation
    assert extracted["primary_type"] == "table"
    assert confidence["table"] > confidence.get("text", 0)

    # Should include alternative interpretations
    assert "alternatives" in extracted
```

### 5. Performance Requirements Tests

#### Test: Table Parsing Performance
```python
def test_table_parsing_performance():
    """Test table parsing meets performance requirements."""
    sig = create_signature("content -> table_data: list[dict]")
    handler = TableHandler(sig)

    # Generate large table
    large_table = "| Col1 | Col2 | Col3 | Col4 | Col5 |\n|------|------|------|------|------|\n"
    for i in range(1000):
        large_table += f"| val{i}_1 | val{i}_2 | val{i}_3 | val{i}_4 | val{i}_5 |\n"

    import time
    start = time.perf_counter()

    parsed = handler.parse_table_content(large_table)

    elapsed = time.perf_counter() - start

    assert len(parsed["table_data"]) == 1000
    assert elapsed < 2.0  # Should parse 1000 rows in < 2 seconds
```

#### Test: Code Block Parsing Performance
```python
def test_code_parsing_performance():
    """Test code block parsing performance."""
    sig = create_signature("content -> code_blocks: list[dict]")
    handler = CodeBlockHandler(sig)

    # Generate content with many code blocks
    content_parts = []
    for i in range(100):
        content_parts.append(f"Section {i}\n\n```python\ndef func_{i}():\n    return {i}\n```\n")

    large_content = "\n".join(content_parts)

    import time
    start = time.perf_counter()

    parsed = handler.parse_code_blocks(large_content)

    elapsed = time.perf_counter() - start

    assert len(parsed["code_blocks"]) == 100
    assert elapsed < 1.0  # Should parse 100 code blocks in < 1 second
```

#### Test: Mixed Content Performance
```python
def test_mixed_content_performance():
    """Test performance with large mixed content documents."""
    sig = create_signature("content -> sections: list[dict]")
    handler = MixedContentHandler(sig)

    # Create large mixed document
    mixed_doc = "# Large Document\n\n"
    for i in range(50):
        mixed_doc += f"""
## Section {i}

Content paragraph {i}.

| Item | Value |
|------|-------|
| A{i} | {i*10} |
| B{i} | {i*20} |

```python
def section_{i}():
    return {i}
```
"""

    import time
    start = time.perf_counter()

    parsed = handler.parse_mixed_content(mixed_doc)

    elapsed = time.perf_counter() - start

    assert len(parsed["sections"]) >= 50
    assert elapsed < 5.0  # Should parse large mixed document in < 5 seconds
```

#### Test: Memory Efficiency
```python
def test_memory_efficiency():
    """Test memory usage during parsing operations."""
    import psutil
    import gc

    sig = create_signature("content -> data: dict")
    handler = MixedContentHandler(sig)

    process = psutil.Process()
    initial_memory = process.memory_info().rss

    # Parse many documents
    for i in range(100):
        content = f"""
# Document {i}

| Col1 | Col2 |
|------|------|
| A{i} | B{i} |

```python
def func_{i}():
    return {i}
```
"""
        handler.parse_mixed_content(content)

        if i % 20 == 0:
            gc.collect()

    final_memory = process.memory_info().rss
    memory_growth = final_memory - initial_memory

    # Should not grow memory excessively
    assert memory_growth < 100 * 1024 * 1024  # < 100MB growth
```

### 6. Integration with Adapters Tests

#### Test: Table Handler with JSON Adapter
```python
def test_table_json_adapter_integration():
    """Test table handler integration with JSON adapter."""
    sig = create_signature("content -> table_json: dict")

    table_handler = TableHandler(sig)
    json_adapter = JSONAdapter(sig)

    table_content = """
| Product | Price | Stock |
|---------|-------|-------|
| Laptop | 999.99 | 5 |
| Mouse | 29.99 | 50 |
"""

    # Parse with table handler
    table_data = table_handler.parse_table_content(table_content)

    # Convert to JSON format
    json_output = json_adapter.format_output(table_data)

    assert "table_json" in json_output
    json_data = json.loads(json_output["table_json"])
    assert len(json_data) == 2
    assert json_data[0]["Product"] == "Laptop"
```

#### Test: Code Handler with Chat Adapter
```python
def test_code_chat_adapter_integration():
    """Test code handler integration with chat adapter."""
    sig = create_signature("content -> code_analysis: str")

    code_handler = CodeBlockHandler(sig)
    chat_adapter = ChatAdapter(sig)

    code_content = """
Here's the implementation:

```python
def calculate_average(numbers):
    if not numbers:
        return 0
    return sum(numbers) / len(numbers)
```

This function handles the edge case of empty lists.
"""

    # Extract code with handler
    code_data = code_handler.parse_code_blocks(code_content)

    # Format for chat response
    chat_response = chat_adapter.format_system_prompt(
        additional_context=code_data
    )

    assert "calculate_average" in chat_response
    assert "python" in chat_response.lower()
```

#### Test: Markdown Handler with XML Adapter
```python
def test_markdown_xml_adapter_integration():
    """Test markdown handler integration with XML adapter."""
    sig = create_signature("content -> document_structure: dict")

    md_handler = MarkdownHandler(sig)
    xml_adapter = XMLAdapter(sig)

    markdown_content = """
# Main Title

## Section 1

Content here.

### Subsection

More content.

## Section 2

Final content.
"""

    # Parse structure with markdown handler
    structure_data = md_handler.parse_header_structure(markdown_content)

    # Convert to XML format
    xml_output = xml_adapter.format_output(structure_data)

    assert "<document_structure>" in xml_output
    assert "<headers>" in xml_output
    assert "Main Title" in xml_output
```

### 7. Edge Cases and Malformed Content Tests

#### Test: Malformed Table Recovery
```python
def test_malformed_table_recovery():
    """Test recovery from malformed table structures."""
    sig = create_signature("content -> recovered_data: list[dict], warnings: list[str]")
    handler = TableHandler(sig, strict=False)

    malformed_tables = [
        # Inconsistent column counts
        "| A | B | C |\n|---|---|\n| 1 | 2 |\n| 3 | 4 | 5 | 6 |",

        # Mixed separators
        "A,B,C\n1|2|3\n4,5,6",

        # Broken markdown syntax
        "| A | B\n---\n| 1 | 2 |",

        # Missing header separator
        "| A | B |\n| 1 | 2 |\n| 3 | 4 |"
    ]

    for malformed in malformed_tables:
        parsed = handler.parse_table_content(malformed)

        assert "recovered_data" in parsed
        assert "warnings" in parsed
        assert len(parsed["warnings"]) > 0  # Should report issues

        # Should still extract some data
        if parsed["recovered_data"]:
            assert isinstance(parsed["recovered_data"], list)
```

#### Test: Incomplete Code Block Handling
```python
def test_incomplete_code_blocks():
    """Test handling of incomplete or malformed code blocks."""
    sig = create_signature("content -> code_data: list[dict], errors: list[str]")
    handler = CodeBlockHandler(sig, strict=False)

    incomplete_code_examples = [
        # Missing closing backticks
        "```python\ndef incomplete():\n    return",

        # Unmatched backticks
        "```\nsome code\n``",

        # Invalid language tag
        "```not-a-language\ncode here\n```",

        # Nested code blocks
        "```python\n# comment\n```python\nprint('nested')\n```\n```"
    ]

    for incomplete in incomplete_code_examples:
        parsed = handler.parse_code_blocks(incomplete)

        assert "code_data" in parsed
        assert "errors" in parsed

        # Should handle gracefully
        if parsed["errors"]:
            assert isinstance(parsed["errors"], list)
            assert len(parsed["errors"]) > 0
```

#### Test: Deeply Nested Markdown
```python
def test_deeply_nested_markdown():
    """Test handling of deeply nested markdown structures."""
    sig = create_signature("content -> structure: dict")
    handler = MarkdownHandler(sig)

    # Create deeply nested structure
    deep_content = ""
    for level in range(1, 8):  # H1 through H7 (invalid)
        deep_content += "#" * level + f" Level {level} Header\n\n"
        deep_content += f"Content at level {level}.\n\n"

        if level <= 6:  # Valid markdown headers
            deep_content += f"{'  ' * (level-1)}- List item at level {level}\n"
            deep_content += f"{'  ' * level}- Nested item\n\n"

    parsed = handler.parse_nested_structure(deep_content)

    structure = parsed["structure"]
    assert "warnings" in structure  # Should warn about invalid H7
    assert structure["max_depth"] <= 6  # Should cap at valid levels
```

#### Test: Mixed Encoding Content
```python
def test_mixed_encoding_content():
    """Test handling of content with mixed character encodings."""
    sig = create_signature("content -> cleaned_data: dict")
    handler = MixedContentHandler(sig)

    mixed_encoding_content = """
# Test Document

| Name | Info |
|------|------|
| Café | Price: €10 |
| naïve | Description: "résumé" |

```python
# Comment with émoji: 🐍
def grëët(nåme):
    return f"Héllo, {nåme}! 👋"
```
"""

    parsed = handler.parse_mixed_content(mixed_encoding_content)

    assert "cleaned_data" in parsed
    # Should preserve Unicode characters properly
    content_str = str(parsed["cleaned_data"])
    assert "Café" in content_str
    assert "€" in content_str
    assert "🐍" in content_str
```

#### Test: Large Content Streaming
```python
def test_large_content_streaming():
    """Test streaming processing of very large content."""
    sig = create_signature("content -> processed_chunks: list[dict]")
    handler = MixedContentHandler(sig, streaming=True)

    # Simulate large content that needs streaming
    def generate_large_content():
        for i in range(1000):
            yield f"""
## Section {i}

Content paragraph {i} with some details.

| Col1 | Col2 |
|------|------|
| A{i} | {i*10} |

```python
def func_{i}():
    return {i}
```
"""

    chunks = []
    for chunk in handler.process_streaming_content(generate_large_content()):
        chunks.append(chunk)
        if len(chunks) >= 100:  # Test partial processing
            break

    assert len(chunks) == 100
    assert all("processed_data" in chunk for chunk in chunks)
```

## Integration Tests

### Test: End-to-End Specialized Handler Pipeline
```python
@pytest.mark.integration
async def test_end_to_end_handler_pipeline():
    """Test complete pipeline with multiple specialized handlers."""
    sig = create_signature("""
        document ->
        tables: list[dict],
        code_blocks: list[dict],
        structure: dict,
        summary: str
    """)

    # Create handler pipeline
    pipeline = SpecializedHandlerPipeline([
        TableHandler(sig),
        CodeBlockHandler(sig),
        MarkdownHandler(sig)
    ])

    complex_document = """
# Data Processing Report

## Overview

This report demonstrates the data processing pipeline.

## Input Data

| ID | Name | Value |
|----|------|-------|
| 1 | Alpha | 100 |
| 2 | Beta | 200 |
| 3 | Gamma | 300 |

## Processing Code

```python
def process_data(data):
    total = sum(item['Value'] for item in data)
    average = total / len(data)
    return {
        'total': total,
        'average': average,
        'count': len(data)
    }

# Example usage
input_data = [
    {'ID': 1, 'Name': 'Alpha', 'Value': 100},
    {'ID': 2, 'Name': 'Beta', 'Value': 200},
    {'ID': 3, 'Name': 'Gamma', 'Value': 300}
]

result = process_data(input_data)
print(f"Results: {result}")
```

## Analysis Results

Based on the processing, we found:

- Total value: 600
- Average value: 200
- Data points: 3

### Performance Notes

> The processing completed in under 1ms for this dataset size.

## Conclusions

The pipeline successfully processed all input data.
"""

    # Process through pipeline
    result = await pipeline.process_document(complex_document)

    # Verify all handlers contributed
    assert len(result["tables"]) == 1
    assert len(result["code_blocks"]) >= 1
    assert result["structure"]["type"] == "document"
    assert len(result["structure"]["sections"]) >= 4

    # Verify data extraction quality
    table_data = result["tables"][0]["data"]
    assert len(table_data) == 3
    assert table_data[0]["Name"] == "Alpha"

    code_block = result["code_blocks"][0]
    assert code_block["language"] == "python"
    assert "process_data" in code_block["code"]
```

### Test: Handler Performance with Real Documents
```python
@pytest.mark.integration
def test_real_document_performance():
    """Test handler performance with realistic document sizes."""
    sig = create_signature("content -> processed: dict")
    handler = MixedContentHandler(sig)

    # Load or generate realistic document
    realistic_doc = generate_realistic_document(
        sections=50,
        tables_per_section=2,
        code_blocks_per_section=1,
        avg_section_length=500
    )

    import time
    start = time.perf_counter()

    result = handler.parse_mixed_content(realistic_doc)

    elapsed = time.perf_counter() - start

    # Performance requirements for realistic documents
    assert elapsed < 10.0  # Should process realistic doc in < 10 seconds
    assert len(result["sections"]) >= 50
```

## Acceptance Criteria Validation

- [ ] Table extraction works for markdown, CSV, and ASCII art formats
- [ ] Code block identification handles language tags and indentation
- [ ] Markdown structure parsing extracts headers, lists, and nested content
- [ ] Mixed content format detection and prioritization
- [ ] Performance requirements met for all handler types
- [ ] Integration with existing adapter system
- [ ] Graceful handling of malformed/incomplete content
- [ ] Memory efficient processing of large documents
- [ ] Streaming support for very large content
- [ ] Unicode and special character handling
- [ ] Cross-reference resolution between content sections
- [ ] Error recovery and partial parsing capabilities

## Test Data Requirements

### Sample Table Formats
```python
TABLE_SAMPLES = {
    "markdown": "| A | B |\n|---|---|\n| 1 | 2 |",
    "csv": "name,age,city\nAlice,30,NYC\nBob,25,LA",
    "ascii": "+-----+-----+\n| A   | B   |\n+-----+-----+\n| 1   | 2   |\n+-----+-----+",
    "malformed": "| A | B\n|---\n| 1 | 2 | 3 |"
}
```

### Sample Code Blocks
```python
CODE_SAMPLES = {
    "python": "```python\ndef hello():\n    return 'world'\n```",
    "javascript": "```js\nfunction test() {\n  return true;\n}\n```",
    "indented": "    def indented_code():\n        return 'example'",
    "mixed": "Some text\n```python\ncode here\n```\nMore text"
}
```

### Sample Markdown Structures
```python
MARKDOWN_SAMPLES = {
    "headers": "# H1\n## H2\n### H3",
    "lists": "- Item 1\n  - Nested\n- Item 2",
    "links": "[Link](http://example.com) and [Ref][1]\n[1]: http://ref.com",
    "mixed": "# Title\n\nText with **bold** and `code`."
}
```

## Dependencies

- Core: `re`, `string`, `typing` (stdlib for pattern matching)
- Parsing: `csv`, `html.parser` (stdlib for structured content)
- Optional: `beautifulsoup4` (for complex HTML table parsing)
- Optional: `pygments` (for code syntax validation)
- Integration: `pydantic`, `pydantic_ai`
- Testing: `pytest`, `pytest-asyncio`, `psutil` (for performance tests)
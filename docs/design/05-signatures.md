# LogiLLM v5 Signature System: Requirements & Design

**Version**: 1.0.0
**Date**: 2025-09-23
**Status**: Draft

## Executive Summary

This document outlines the requirements and design for LogiLLM v5's signature system, which defines structured I/O specifications for language model interactions. The design synthesizes the best patterns from DSPy's intuitive string syntax, LogiLLM v1-v4's evolution, and pydantic-ai's type-safe schema generation to create a unified signature system that supports both simple string-based definitions and complex type-safe specifications.

### Key Design Decisions

1. **Dual Syntax Support**: Support both DSPy-style strings (`"text -> summary"`) and Pydantic-based classes
2. **Pydantic Foundation**: Use Pydantic BaseModel as the core foundation for all signatures
3. **Progressive Complexity**: Allow simple string syntax that can evolve to complex typed signatures
4. **Type-Safe by Default**: Full Python type hint support with runtime validation
5. **Agent Integration**: Seamless conversion between signatures and pydantic-ai agents

## 1. Functional Requirements

### FR-1: Signature Definition Methods

#### FR-1.1: String Syntax Support
- **Must support** DSPy-compatible string syntax: `"input -> output"`
- **Must support** typed string syntax: `"text: str -> summary: str, confidence: float"`
- **Must support** method-style syntax: `"classify(text: str) -> sentiment: str"`
- **Must support** field descriptions via pipe: `"text|Input text -> summary|Generated summary"`
- **Must handle** complex type expressions: `"items: list[dict[str, int]] -> result: Optional[str]"`

#### FR-1.2: Class-Based Definitions
- **Must support** Pydantic BaseModel class definitions
- **Must support** Input() and Output() field markers
- **Must support** field descriptions and metadata
- **Must support** constraints and validation rules

```python
class EmailAnalysis(Signature):
    email: str = Input(description="Customer email content")
    priority: int = Output(ge=1, le=5, description="Priority level 1-5")
    category: str = Output(description="Category classification")
```

#### FR-1.3: Dynamic Creation
- **Must support** factory function creation: `create_signature(...)`
- **Must support** decorator-based enhancement: `@signature(...)`
- **Must support** function inference from type hints
- **Must support** example-based signature inference

#### FR-1.4: Multimodal Types
- **Must support** Image, Audio, Video, Document types
- **Must support** Tool/function specifications
- **Must support** conversation History type
- **Must support** loading from paths, URLs, base64, raw bytes

### FR-2: Type System

#### FR-2.1: Basic Types
- **Must support** all Python primitives: `int`, `str`, `float`, `bool`, `bytes`
- **Must support** None and NoneType
- **Must support** datetime types

#### FR-2.2: Generic Types
- **Must support** List, Dict, Set, Tuple with type parameters
- **Must support** Union and Optional types
- **Must support** modern pipe syntax: `str | int`
- **Must support** nested generics: `dict[str, list[Optional[int]]]`

#### FR-2.3: Custom Types
- **Must support** Pydantic models as field types
- **Must support** Enum types for constrained choices
- **Must support** custom type registration
- **Should support** type aliases and NewType

#### FR-2.4: Type Coercion
- **Must support** automatic type coercion with validation
- **Must support** string to list parsing (JSON, CSV, bullets)
- **Must support** fraction parsing (LaTeX, mixed numbers)
- **Must support** flexible datetime parsing

### FR-3: Field Management

#### FR-3.1: Field Classification
- **Must** automatically classify fields as input/output
- **Must** support explicit field type specification
- **Must** preserve field ordering
- **Must** handle optional and required fields

#### FR-3.2: Field Metadata
- **Must support** descriptions for prompt generation
- **Must support** default values
- **Must support** validation constraints
- **Must support** custom metadata storage

#### FR-3.3: Field Operations
- **Must support** adding/removing fields dynamically
- **Must support** updating field metadata
- **Must support** field reordering (insert, append, prepend)
- **Must support** field cloning and modification

### FR-4: Validation and Constraints

#### FR-4.1: Type Validation
- **Must** validate input/output against type annotations
- **Must** provide clear validation error messages
- **Must** support strict and coercive validation modes
- **Must** aggregate all validation errors

#### FR-4.2: Constraint Support
- **Must support** Pydantic constraints (ge, le, min_length, max_length, regex)
- **Must support** custom validators
- **Must support** cross-field validation
- **Must support** choice constraints (enums, literals)

#### FR-4.3: Runtime Validation
- **Must** validate inputs before execution
- **Must** validate outputs after generation
- **Must** support validation bypass for debugging
- **Should** support progressive validation in processing

### FR-5: Example Management

#### FR-5.1: Example Storage
- **Must support** storing input/output examples with signatures
- **Must support** example validation against signature
- **Must support** example metadata and IDs
- **Must support** example deduplication

#### FR-5.2: Example Operations
- **Must support** adding/removing examples
- **Must support** filtering and sampling examples
- **Must support** train/test splitting
- **Must support** JSONL import/export

#### FR-5.3: Example Usage
- **Must** use examples for few-shot prompting
- **Must** support example selection strategies
- **Must** integrate with optimization system
- **Should** support example generation from signatures

### FR-6: Integration Requirements

#### FR-6.1: Provider Integration
- **Must** work with BaseProvider from design document 04-providers.md
- **Must** convert signatures to pydantic-ai agents
- **Must** support all provider capabilities (processing, tools, etc.)
- **Must** generate appropriate prompts for each provider

#### FR-6.2: Agent/Module Integration
- **Must** serve as the I/O contract for agents/modules
- **Must** support signature-based routing
- **Must** enable automatic retry on validation failures
- **Must** support signature composition for complex workflows

#### FR-6.3: Adapter Integration
- **Must** work with JSON, XML, Markdown, YAML adapters
- **Must** provide schema generation for adapters
- **Must** support format-specific validation
- **Must** enable format conversion based on signatures

#### FR-6.4: Optimization Integration
- **Must** support signature optimization (instructions, fields, examples)
- **Must** provide metrics for optimization
- **Must** support hyperparameter extraction from signatures
- **Must** enable signature mutation for optimization

## 2. Non-Functional Requirements

### NFR-1: Performance
- **Must** parse string signatures in <100ms
- **Must** validate typical inputs/outputs in <10ms
- **Must** support lazy evaluation where possible
- **Should** cache parsed signatures and type analysis

### NFR-2: Developer Experience
- **Must** provide intuitive APIs for all experience levels
- **Must** offer clear, actionable error messages
- **Must** support IDE autocompletion and type checking
- **Must** include comprehensive documentation and examples

### NFR-3: Compatibility
 - **Must** work with Python 3.10+

### NFR-4: Extensibility
- **Must** allow custom type registration
- **Must** support signature subclassing
- **Must** provide hooks for custom validation
- **Must** enable metadata extension

### NFR-5: Reliability
- **Must** handle malformed signatures gracefully
- **Must** provide detailed parsing error context
- **Must** support signature serialization/deserialization with version compatibility
- **Must** maintain signature immutability where appropriate
- **Must** provide secure serialization (exclude sensitive data)

## 3. Architecture Design

### 3.1 Core Components

```python
# Core signature base class
class Signature(BaseModel):
    """Base signature class using Pydantic BaseModel with full serialization support."""

    model_config = ConfigDict(
        extra="forbid",
        validate_assignment=True,
        arbitrary_types_allowed=True,
        # Serialization config
        use_enum_values=True,
        json_encoders={
            datetime: lambda v: v.isoformat(),
            Path: str,
            bytes: lambda v: base64.b64encode(v).decode("utf-8"),
        },
        # Version compatibility
        json_schema_extra={
            "version": "1.0",
            "logillm_component": "signature"
        }
    )

    # Class-level attributes
    __signature_instructions__: ClassVar[str] = ""
    __signature_examples__: ClassVar[list[Example]] = []
    __signature_metadata__: ClassVar[dict[str, Any]] = {}
    __signature_version__: ClassVar[str] = "1.0"

    # Instance metadata for serialization
    _created_at: datetime = PrivateAttr(default_factory=lambda: datetime.now(UTC))
    _signature_hash: Optional[str] = PrivateAttr(default=None)

    @property
    def input_fields(self) -> dict[str, FieldInfo]:
        """Get all input fields."""
        return {
            name: field for name, field in self.model_fields.items()
            if field.json_schema_extra and
            field.json_schema_extra.get("__logillm_field_type") == "input"
        }

    @property
    def output_fields(self) -> dict[str, FieldInfo]:
        """Get all output fields."""
        return {
            name: field for name, field in self.model_fields.items()
            if field.json_schema_extra and
            field.json_schema_extra.get("__logillm_field_type") == "output"
        }

    def to_agent_output_type(self) -> type[BaseModel]:
        """Convert to pydantic-ai output type."""
        # Create dynamic Pydantic model from output fields
        return create_model(
            f"{self.__class__.__name__}Output",
            **{name: (field.annotation, field) for name, field in self.output_fields.items()}
        )

    # Serialization methods
    def model_dump_signature(
        self,
        exclude_examples: bool = False,
        exclude_fields: Optional[set[str]] = None
    ) -> dict:
        """Export signature as dict for persistence with full metadata.

        Args:
            exclude_examples: Whether to exclude examples from serialization
            exclude_fields: Optional set of field names to explicitly exclude
                          (e.g., for sensitive data). User must specify what to exclude.

        Returns a complete representation that can be used to reconstruct
        the signature exactly, including all metadata and type information.
        """
        base_data = {
            "version": self.__signature_version__,
            "type": "signature",
            "class_name": self.__class__.__name__,
            "created_at": self._created_at.isoformat(),
            "hash": self.signature_hash(),
            "instructions": self.__signature_instructions__,
            "input_fields": {
                name: self._serialize_field(field)
                for name, field in self.input_fields.items()
            },
            "output_fields": {
                name: self._serialize_field(field)
                for name, field in self.output_fields.items()
            },
            "examples": [] if exclude_examples else [
                ex.model_dump() for ex in self.__signature_examples__
            ],
            "metadata": self.__signature_metadata__,
            "instance_data": self.model_dump(mode="json", exclude=exclude_fields or set()),
        }

        # Apply field-level exclusions
        if exclude_fields:
            for field in exclude_fields:
                base_data.pop(field, None)

        return base_data

    @classmethod
    def model_validate_signature(cls, data: dict | str | Path) -> "Signature":
        """Load signature from dict/JSON/file with version compatibility.

        Handles version migration automatically and validates the loaded
        signature against the current schema.
        """
        if isinstance(data, Path):
            data = json.loads(data.read_text())
        elif isinstance(data, str):
            data = json.loads(data)

        # Check version and migrate if needed
        version = data.get("version", "1.0")
        if version != cls.__signature_version__:
            data = cls._migrate_version(version, data)

        # Reconstruct the signature class
        sig_class = cls._reconstruct_signature_class(data)

        # Create instance with saved data
        instance_data = data.get("instance_data", {})
        return sig_class(**instance_data)

    def save(
        self,
        path: Path,
        format: Literal["json", "yaml"] = "json",
        exclude_fields: Optional[set[str]] = None
    ):
        """Save signature to file with specified format.

        Args:
            path: File path to save to
            format: File format (json or yaml)
            exclude_fields: Optional set of field names to explicitly exclude
                          (e.g., for sensitive data)
        """
        data = self.model_dump_signature(exclude_fields=exclude_fields)

        if format == "json":
            path.write_text(json.dumps(data, indent=2))
        elif format == "yaml":
            import yaml
            path.write_text(yaml.safe_dump(data, default_flow_style=False))
        else:
            raise ValueError(f"Unsupported format: {format}")

    @classmethod
    def load(cls, path: Path) -> "Signature":
        """Load signature from file with auto-format detection."""
        if path.suffix in [".yaml", ".yml"]:
            import yaml
            data = yaml.safe_load(path.read_text())
        else:
            data = json.loads(path.read_text())

        return cls.model_validate_signature(data)

    def signature_hash(self) -> str:
        """Generate stable hash for signature identity."""
        if self._signature_hash is None:
            import hashlib
            # Hash the signature structure (not instance data)
            data = {
                "class": self.__class__.__name__,
                "inputs": sorted(self.input_fields.keys()),
                "outputs": sorted(self.output_fields.keys()),
                "instructions": self.__signature_instructions__,
            }
            self._signature_hash = hashlib.sha256(
                json.dumps(data, sort_keys=True).encode()
            ).hexdigest()[:16]
        return self._signature_hash

    @staticmethod
    def _serialize_field(field: FieldInfo) -> dict:
        """Serialize field info for storage."""
        return {
            "type": str(field.annotation),
            "default": field.default if field.default is not PydanticUndefined else None,
            "description": field.description,
            "metadata": field.json_schema_extra or {},
            "constraints": {
                k: v for k, v in field.__dict__.items()
                if k in ["gt", "ge", "lt", "le", "min_length", "max_length", "pattern"]
            }
        }

    @classmethod
    def _migrate_version(cls, from_version: str, data: dict) -> dict:
        """Migrate data from older version to current."""
        migrations = {
            "0.9": cls._migrate_v09_to_v10,
            # Add more migrations as needed
        }

        if from_version in migrations:
            data = migrations[from_version](data)

        return data

    @classmethod
    def _migrate_v09_to_v10(cls, data: dict) -> dict:
        """Example migration from v0.9 to v1.0."""
        # Rename old field names
        if "input_schema" in data:
            data["input_fields"] = data.pop("input_schema")
        if "output_schema" in data:
            data["output_fields"] = data.pop("output_schema")
        data["version"] = "1.0"
        return data

    @classmethod
    def _reconstruct_signature_class(cls, data: dict) -> type["Signature"]:
        """Reconstruct signature class from serialized data."""
        # This would dynamically create the signature class with all fields
        # For now, return the base class (would be enhanced in implementation)
        return cls
```

### 3.2 Parser Architecture

```python
class SignatureParser:
    """Universal signature parser supporting multiple syntax styles."""

    def parse(self, signature_str: str) -> type[Signature]:
        """Parse string signature into Signature class.

        Supports:
        - Arrow syntax: "text: str -> summary: str"
        - Method syntax: "classify(text: str) -> sentiment: str"
        - Simple syntax: "question -> answer"
        - DSPy syntax: "input1, input2 -> output1, output2"
        """
        # Detect syntax style
        if "(" in signature_str and ")" in signature_str:
            return self._parse_method_syntax(signature_str)
        elif "->" in signature_str:
            return self._parse_arrow_syntax(signature_str)
        else:
            return self._parse_legacy_syntax(signature_str)

    def _parse_arrow_syntax(self, signature_str: str) -> type[Signature]:
        """Parse arrow-style syntax."""
        # Split on arrow
        input_part, output_part = signature_str.split("->", 1)

        # Parse fields with type annotations
        input_fields = self._parse_fields(input_part.strip(), "input")
        output_fields = self._parse_fields(output_part.strip(), "output")

        # Create dynamic signature class
        return self._create_signature_class(input_fields, output_fields)
```

### 3.3 Field System

```python
def Input(
    default: Any = PydanticUndefined,
    *,
    description: str = None,
    **pydantic_kwargs
) -> FieldInfo:
    """Create an input field for a signature.

    Example:
        class MySignature(Signature):
            text: str = Input(description="Text to process")
            max_length: int = Input(100, description="Maximum length")
    """
    json_schema_extra = {
        "__logillm_field_type": "input",
        "description": description
    }
    return Field(default, json_schema_extra=json_schema_extra, **pydantic_kwargs)

def Output(
    default: Any = PydanticUndefined,
    *,
    description: str = None,
    **pydantic_kwargs
) -> FieldInfo:
    """Create an output field for a signature."""
    json_schema_extra = {
        "__logillm_field_type": "output",
        "description": description
    }
    return Field(default, json_schema_extra=json_schema_extra, **pydantic_kwargs)
```

### 3.4 Factory System

```python
def create_signature(
    spec: str | type | Callable | dict | list[Example],
    *,
    instructions: str = None,
    examples: list[Example] = None,
    metadata: dict[str, Any] = None,
    **kwargs
) -> type[Signature]:
    """Universal signature creation function.

    Examples:
        # From string
        QA = create_signature("question -> answer")

        # From function
        @create_signature
        def classify(text: str) -> str:
            '''Classify the sentiment.'''
            pass

        # From examples
        sig = create_signature([
            {"input": {"text": "hello"}, "output": {"sentiment": "positive"}}
        ])
    """
    if isinstance(spec, str):
        parser = SignatureParser()
        sig_class = parser.parse(spec)
    elif isinstance(spec, type) and issubclass(spec, Signature):
        sig_class = spec
    elif callable(spec):
        sig_class = signature_from_function(spec)
    elif isinstance(spec, dict):
        sig_class = signature_from_dict(spec)
    elif isinstance(spec, list):
        sig_class = signature_from_examples(spec)
    else:
        raise ValueError(f"Unsupported spec type: {type(spec)}")

    # Apply modifications
    if instructions:
        sig_class.__signature_instructions__ = instructions
    if examples:
        sig_class.__signature_examples__ = examples
    if metadata:
        sig_class.__signature_metadata__.update(metadata)

    return sig_class
```

### 3.5 Integration Layer

```python
class SignatureAdapter:
    """Adapts signatures for use with pydantic-ai agents."""

    @staticmethod
    def to_agent(
        signature: type[Signature],
        model: str,
        **agent_kwargs
    ) -> Agent:
        """Convert signature to pydantic-ai agent.

        Example:
            sig = create_signature("text -> summary")
            agent = SignatureAdapter.to_agent(sig, "openai:gpt-4o")
            result = await agent.run({"text": "Long article..."})
        """
        from pydantic_ai import Agent

        # Extract output type
        output_type = signature.to_agent_output_type()

        # Build system prompt from signature
        system_prompt = SignatureAdapter._build_system_prompt(signature)

        # Create agent with signature integration
        agent = Agent(
            model=model,
            result_type=output_type,
            system_prompt=system_prompt,
            **agent_kwargs
        )

        # Add examples as few-shot demonstrations
        if signature.__signature_examples__:
            SignatureAdapter._add_examples_to_agent(agent, signature)

        return agent

    @staticmethod
    def _build_system_prompt(signature: type[Signature]) -> str:
        """Build system prompt from signature metadata."""
        parts = []

        # Add instructions
        if signature.__signature_instructions__:
            parts.append(signature.__signature_instructions__)
        else:
            # Generate default instructions
            input_names = ", ".join(f"`{name}`" for name in signature.input_fields)
            output_names = ", ".join(f"`{name}`" for name in signature.output_fields)
            parts.append(f"Given the fields {input_names}, produce the fields {output_names}.")

        # Add field descriptions
        for name, field in signature.model_fields.items():
            if field.description:
                field_type = field.json_schema_extra.get("__logillm_field_type", "field")
                parts.append(f"{field_type.title()} '{name}': {field.description}")

        return "\n".join(parts)
```

### 3.6 Multimodal Type Support

```python
@dataclass
class Image:
    """Image content for multimodal signatures."""
    data: bytes
    format: str = "jpeg"
    metadata: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_path(cls, path: str | Path) -> "Image":
        """Load image from file path."""
        path = Path(path)
        with open(path, "rb") as f:
            data = f.read()
        format = path.suffix.lstrip(".").lower()
        return cls(data=data, format=format)

    @classmethod
    def from_url(cls, url: str) -> "Image":
        """Load image from URL."""
        import httpx
        response = httpx.get(url)
        response.raise_for_status()
        content_type = response.headers.get("content-type", "image/jpeg")
        format = content_type.split("/")[-1]
        return cls(data=response.content, format=format)

    def to_pydantic_ai(self) -> "pydantic_ai.messages.Image":
        """Convert to pydantic-ai Image type."""
        from pydantic_ai.messages import Image as PAImage
        if self.format in ["jpeg", "jpg"]:
            media_type = "image/jpeg"
        elif self.format == "png":
            media_type = "image/png"
        else:
            media_type = f"image/{self.format}"
        return PAImage(data=self.data, media_type=media_type)

# Similar implementations for Audio, Video, Document types
```

### 3.7 Example Management

```python
class Example(BaseModel):
    """Example input/output pair for signatures with full serialization."""

    model_config = ConfigDict(
        extra="allow",  # Allow additional metadata
        validate_assignment=True,
        json_encoders={
            datetime: lambda v: v.isoformat(),
            bytes: lambda v: base64.b64encode(v).decode("utf-8"),
        }
    )

    input: dict[str, Any]
    output: dict[str, Any]
    metadata: dict[str, Any] = Field(default_factory=dict)
    id: str = Field(default_factory=lambda: str(uuid.uuid4()))
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    # Optional fields for tracking
    source: Optional[str] = None  # Where example came from
    score: Optional[float] = None  # Quality score if rated
    tags: list[str] = Field(default_factory=list)

    def validate(self, signature: type[Signature]) -> list[ValidationError]:
        """Validate example against signature."""
        errors = []

        # Validate input fields
        try:
            sig_instance = signature(**self.input)
        except ValidationError as e:
            errors.append(e)

        # Validate output fields match signature
        for name in self.output:
            if name not in signature.output_fields:
                errors.append(
                    ValidationError(f"Unknown output field: {name}")
                )

        return errors

    def to_jsonl(self) -> str:
        """Export as JSONL format for dataset storage."""
        return json.dumps(self.model_dump(mode="json"))

    @classmethod
    def from_jsonl(cls, line: str) -> "Example":
        """Load from JSONL line."""
        return cls.model_validate_json(line)

class ExampleSet(BaseModel):
    """Collection of examples for a signature with serialization support."""

    model_config = ConfigDict(
        validate_assignment=True,
        json_encoders={
            datetime: lambda v: v.isoformat(),
        }
    )

    examples: list[Example] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    version: str = Field(default="1.0")

    def add(self, example: Example) -> None:
        """Add example to set."""
        self.examples.append(example)

    def sample(self, n: int, seed: int = None) -> list[Example]:
        """Sample n examples."""
        import random
        if seed:
            random.seed(seed)
        return random.sample(self.examples, min(n, len(self.examples)))

    def split(self, test_size: float = 0.2) -> tuple["ExampleSet", "ExampleSet"]:
        """Split into train/test sets."""
        n_test = int(len(self.examples) * test_size)
        test_examples = self.sample(n_test)
        train_examples = [e for e in self.examples if e not in test_examples]
        return ExampleSet(examples=train_examples), ExampleSet(examples=test_examples)

    def save_jsonl(self, path: Path):
        """Save examples as JSONL file."""
        with open(path, "w") as f:
            for example in self.examples:
                f.write(example.to_jsonl() + "\n")

    @classmethod
    def load_jsonl(cls, path: Path) -> "ExampleSet":
        """Load examples from JSONL file."""
        examples = []
        with open(path) as f:
            for line in f:
                if line.strip():
                    examples.append(Example.from_jsonl(line))
        return cls(examples=examples)

    def to_dataset_hash(self) -> str:
        """Generate stable hash for dataset identity (used in optimization)."""
        import hashlib
        # Sort by ID for stable ordering
        sorted_examples = sorted(self.examples, key=lambda e: e.id)
        data = [e.model_dump(mode="json", exclude={"created_at"}) for e in sorted_examples]
        return hashlib.sha256(
            json.dumps(data, sort_keys=True).encode()
        ).hexdigest()[:16]
```

## 4. Implementation Plan

### Phase 1: Core Foundation (Week 1-2)
1. Implement base Signature class with Pydantic foundation
2. Create Input() and Output() field functions
3. Build basic string parser for arrow syntax
4. Create factory system with string support
5. Write comprehensive unit tests

### Phase 2: Advanced Parsing (Week 3)
1. Add method-style syntax parsing
2. Implement complex type expression handling
3. Add advanced parsing features
4. Support field descriptions and metadata
5. Add validation and error handling

### Phase 3: Integration Layer (Week 4)
1. Build SignatureAdapter for pydantic-ai integration
2. Implement provider integration from 04-providers.md
3. Add example management system
4. Create multimodal type support
5. Test with real providers

### Phase 4: Advanced Features (Week 5-6)
1. Add decorator system
2. Implement dynamic signature operations
3. Build optimization hooks
4. Add serialization/deserialization
5. Finalize serialization/deserialization

## 5. Testing Strategy

### Unit Testing
- Test all parsing syntax variations
- Test type validation and coercion
- Test field operations
- Test example management
- Test error handling

### Integration Testing
- Test with pydantic-ai agents
- Test with all providers
- Test with adapters
- Test with optimization system
- Test multimodal types
- Use default integration models: Anthropic `claude-sonnet-4-20250514`, OpenAI `gpt-5-mini`, Google GenAI `gemini-2.5-flash`.

### Performance Testing
- Benchmark parsing performance
- Measure validation overhead
- Test memory usage
- Profile hot paths

<!-- Migration content removed: no v4/DSPy backward-compatibility requirement for v5. -->

## 7. Example Usage

### Basic String Syntax
```python
# Simple Q&A
qa = create_signature("question -> answer")

# With types
classifier = create_signature("text: str -> category: str, confidence: float")

# Method style
sentiment = create_signature("analyze(text: str, context: str) -> sentiment: str")
```

### Class-Based Definition
```python
class EmailAnalysis(Signature):
    """Analyze customer emails for insights."""

    email: str = Input(description="Customer email content")
    context: str = Input(description="Additional context", default="")

    priority: int = Output(ge=1, le=5, description="Priority level")
    category: str = Output(description="Category classification")
    summary: str = Output(max_length=200, description="Brief summary")
    requires_followup: bool = Output(description="Needs follow-up")
```

### With Examples
```python
sig = create_signature(
    "text -> sentiment",
    examples=[
        Example(
            input={"text": "I love this product!"},
            output={"sentiment": "positive"}
        ),
        Example(
            input={"text": "This is terrible."},
            output={"sentiment": "negative"}
        )
    ]
)
```

### Multimodal Signature
```python
class ImageAnalysis(Signature):
    """Analyze images with text prompts."""

    image: Image = Input(description="Image to analyze")
    prompt: str = Input(description="Analysis prompt")

    description: str = Output(description="Image description")
    objects: list[str] = Output(description="Detected objects")
    confidence: float = Output(ge=0, le=1, description="Confidence score")

# Usage
img = Image.from_path("photo.jpg")
result = await analyze(image=img, prompt="What objects are visible?")
```

### Agent Integration
```python
# Create signature
sig = create_signature("question: str -> answer: str, sources: list[str]")

# Convert to agent
agent = SignatureAdapter.to_agent(sig, "openai:gpt-4o")

# Execute
result = await agent.run({"question": "What is the capital of France?"})
print(result.answer)  # "Paris"
print(result.sources)  # ["https://..."]
```

## 8. Open Questions

1. **processing Support**: How should signatures handle processing validation?
2. **Async Validation**: Should validation be async for expensive checks?
3. **Caching Strategy**: What signature components should be cached?
4. **Provider Hints**: Should signatures include provider-specific hints?
5. **Tool Integration**: How should tool calls be represented in signatures?

## 9. Success Metrics

- **Adoption**: 90% of users prefer new signature system
- **Performance**: <100ms parsing, <10ms validation
- **Compatibility**: Stable v5 API and behavior across releases
- **Type Safety**: Zero runtime type errors in production
- **Developer Experience**: 4.5+ satisfaction rating

## 10. Risks and Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| Complex parsing logic | High maintenance burden | Use well-tested parser libraries, extensive tests |
| Pydantic version conflicts | Breaking changes | Pin Pydantic version, test multiple versions |
| Performance overhead | Slow execution | Lazy evaluation, caching, profiling |
| Public API drift | Low adoption | Clear change logs; semantic versioning |
| Type system limitations | Feature gaps | Extensible type registration system |

## Conclusion

The LogiLLM v5 signature system combines the best of DSPy's intuitive string syntax, LogiLLM's powerful type system, and pydantic-ai's robust validation to create a unified, type-safe, and developer-friendly signature system. The architecture provides progressive complexity, allowing users to start with simple strings and evolve to complex typed signatures as needed, while maintaining full compatibility and integration with the broader LogiLLM ecosystem.

## 11. Performance SLAs

### Component-Specific Performance Requirements

Signature parsing and validation must be fast as it's on the critical path:

| Metric | Target | Critical Threshold | Notes |
|--------|--------|-------------------|--------|
| **Latency** |
| String parsing | < 1ms (p50), < 5ms (p95) | < 20ms | DSPy syntax |
| Class creation | < 0.5ms (p50), < 2ms (p95) | < 10ms | Dynamic class generation |
| Field validation | < 0.1ms (p50), < 0.5ms (p95) | < 2ms | Per field |
| Agent conversion | < 5ms (p50), < 20ms (p95) | < 50ms | To pydantic-ai agent |
| **Throughput** |
| Signatures parsed/sec | > 10,000 | > 1,000 | String syntax |
| Validations/sec | > 50,000 | > 10,000 | Field validation |
| **Resource Usage** |
| Memory per signature | < 5KB | < 50KB | Class definition |
| Cache size | < 10MB | < 100MB | Parsed signatures |
| CPU usage | < 1% | < 5% | During parsing |
| **Reliability** |
| Parse success rate | > 99% | > 95% | Valid syntax |
| Validation accuracy | 100% | 99.9% | Type checking |

### Performance Optimizations

1. **Parse Caching**: Cache parsed signatures by hash
2. **Lazy Field Creation**: Create fields only when accessed
3. **Compiled Regexes**: Pre-compile all parsing patterns
4. **Type Cache**: Cache resolved type annotations
5. **Fast Path**: Optimize common signature patterns

# Test Specification: Tool Integration (Task 004)

## Overview
Comprehensive test suite for LogiLLM v5 tool integration covering decorator-based registration, dependency injection, tool execution, MCP support, and integration with pydantic-ai's tool system.

## Test Categories

### 1. Basic Tool Registration Tests

#### Test 1.1: Simple Function Tool
- **Purpose**: Register a basic Python function as a tool
- **Implementation**: Function with type hints, no dependencies
- **Expected**: Tool registered, schema generated, callable from module
- **Validation**: JSON schema matches function signature

#### Test 1.2: Async Function Tool
- **Purpose**: Register an async function as a tool
- **Implementation**: Async function with await operations
- **Expected**: Tool executes asynchronously
- **Validation**: Returns awaitable results

#### Test 1.3: Tool with Complex Types
- **Purpose**: Register tool with complex parameter/return types
- **Implementation**: Lists, dicts, Pydantic models as parameters
- **Expected**: Proper schema generation for complex types
- **Validation**: Type validation on inputs/outputs

#### Test 1.4: Multiple Tool Registration
- **Purpose**: Register multiple tools to single module
- **Implementation**: 5+ tools with different signatures
- **Expected**: All tools accessible, no name conflicts
- **Validation**: Each tool independently callable

### 2. Decorator-Based Registration

#### Test 2.1: @module.tool Decorator
- **Purpose**: Register tools via decorator syntax
- **Implementation**: Decorate functions directly on module
- **Expected**: Tools automatically registered
- **Example**:
```python
@module.tool
def calculate(x: int, y: int) -> int:
    return x + y
```

#### Test 2.2: Tool with Custom Name
- **Purpose**: Override tool name via decorator
- **Implementation**: @module.tool(name="custom_name")
- **Expected**: Tool registered with custom name
- **Validation**: Original function name still accessible

#### Test 2.3: Tool with Description
- **Purpose**: Add tool descriptions for LLM context
- **Implementation**: @module.tool(description="...")
- **Expected**: Description included in schema
- **Validation**: LLM uses description appropriately

#### Test 2.4: Conditional Tool Registration
- **Purpose**: Register tools based on conditions
- **Implementation**: Tools registered only if certain deps available
- **Expected**: Dynamic tool availability
- **Validation**: Tools present/absent based on context

### 3. Dependency Injection Tests

#### Test 3.1: RunContext Injection
- **Purpose**: Inject RunContext into tool functions
- **Implementation**: Tool with ctx: RunContext[DepsT] parameter
- **Expected**: Context automatically injected
- **Example**:
```python
@module.tool
def get_user(ctx: RunContext[AppDeps], user_id: str) -> User:
    return ctx.deps.database.get_user(user_id)
```

#### Test 3.2: Custom Dependencies
- **Purpose**: Inject custom dependency types
- **Implementation**: Define DepsT dataclass with resources
- **Expected**: Dependencies available in tools
- **Validation**: Correct deps instance injected

#### Test 3.3: Mixed Tool Types
- **Purpose**: Mix context-aware and plain tools
- **Implementation**: Some tools with ctx, some without
- **Expected**: Both types work correctly
- **Validation**: Proper parameter handling

#### Test 3.4: Dependency Lifecycle
- **Purpose**: Verify dependency initialization/cleanup
- **Implementation**: Deps with setup/teardown
- **Expected**: Proper lifecycle management
- **Validation**: Resources cleaned up after execution

### 4. Tool Execution Tests

#### Test 4.1: Direct Tool Call
- **Purpose**: Execute tool directly from module
- **Implementation**: Module calls registered tool
- **Expected**: Tool executes with correct params
- **Validation**: Return value matches expected

#### Test 4.2: Tool Error Handling
- **Purpose**: Handle tool execution errors
- **Implementation**: Tool that raises exceptions
- **Expected**: Graceful error handling
- **Validation**: ModelRetry or error message returned

#### Test 4.3: Tool with Side Effects
- **Purpose**: Tools that modify external state
- **Implementation**: File I/O, API calls, database writes
- **Expected**: Side effects executed correctly
- **Validation**: External state modified as expected

#### Test 4.4: Tool Timeout
- **Purpose**: Handle long-running tools
- **Implementation**: Tool with configurable timeout
- **Expected**: Timeout enforced, clean cancellation
- **Validation**: TimeoutError raised appropriately

### 5. ReAct Module Integration

#### Test 5.1: Basic ReAct with Tools
- **Purpose**: ReAct module using tools for reasoning
- **Implementation**: Math problem requiring calculator tool
- **Expected**: Thought → Action → Observation cycle
- **Validation**: Correct final answer

#### Test 5.2: Multi-Step Tool Usage
- **Purpose**: Complex reasoning with multiple tool calls
- **Implementation**: Task requiring 3+ different tools
- **Expected**: Proper tool sequencing
- **Validation**: All tools called in correct order

#### Test 5.3: Tool Choice Strategy
- **Purpose**: LLM selects appropriate tool
- **Implementation**: Multiple tools available, LLM picks
- **Expected**: Correct tool selected for task
- **Validation**: Reasoning explains tool choice

#### Test 5.4: Finish Tool
- **Purpose**: Signal completion with finish tool
- **Implementation**: Built-in finish tool
- **Expected**: ReAct loop terminates properly
- **Validation**: Final answer extracted

### 6. Schema Generation Tests

#### Test 6.1: Basic Type Schema
- **Purpose**: Generate JSON schema for simple types
- **Implementation**: int, str, float, bool parameters
- **Expected**: Correct JSON schema
- **Validation**: Schema validates sample inputs

#### Test 6.2: Pydantic Model Schema
- **Purpose**: Generate schema for Pydantic models
- **Implementation**: Tool accepting BaseModel subclass
- **Expected**: Nested schema with field validation
- **Validation**: Complex objects validated

#### Test 6.3: Optional and Default Values
- **Purpose**: Handle optional params and defaults
- **Implementation**: Optional[T], default values
- **Expected**: Schema reflects optionality
- **Validation**: Defaults applied correctly

#### Test 6.4: Enum and Literal Types
- **Purpose**: Schema for constrained types
- **Implementation**: Enum, Literal["a", "b"]
- **Expected**: Schema with enum constraints
- **Validation**: Invalid values rejected

### 7. MCP (Model Context Protocol) Tests

#### Test 7.1: MCP Server Discovery
- **Purpose**: Discover tools from MCP server
- **Implementation**: Connect to MCP endpoint
- **Expected**: Tools discovered dynamically
- **Validation**: Tool list matches server

#### Test 7.2: MCP Tool Execution
- **Purpose**: Execute tools via MCP protocol
- **Implementation**: Call MCP-provided tool
- **Expected**: Request sent, response received
- **Validation**: Correct MCP message format

#### Test 7.3: MCP Error Handling
- **Purpose**: Handle MCP communication errors
- **Implementation**: Network failures, invalid responses
- **Expected**: Graceful degradation
- **Validation**: Fallback behavior works

#### Test 7.4: MCP Tool Updates
- **Purpose**: Handle dynamic tool updates
- **Implementation**: Tools added/removed at runtime
- **Expected**: Tool registry updated
- **Validation**: New tools available immediately

### 8. Provider-Specific Tool Tests

#### Test 8.1: Anthropic Tool Calling
- **Purpose**: Test with Claude's tool system
- **Implementation**: Tools with Anthropic-specific features
- **Expected**: Tools work with Claude
- **Models**: claude-sonnet-4-20250514

#### Test 8.2: OpenAI Function Calling
- **Purpose**: Test with GPT's function calling
- **Implementation**: Parallel tool calls
- **Expected**: Multiple tools in single request
- **Models**: gpt-5-mini

#### Test 8.3: Google Gemini Tools
- **Purpose**: Test with Gemini's tool system
- **Implementation**: Tools with Google-specific features
- **Expected**: Tools work with Gemini
- **Models**: gemini-2.5-flash

#### Test 8.4: Cross-Provider Compatibility
- **Purpose**: Same tools work across providers
- **Implementation**: Single tool set, multiple models
- **Expected**: Consistent behavior
- **Validation**: Same results from all providers

### 9. Advanced Tool Patterns

#### Test 9.1: Tool Composition
- **Purpose**: Tools that call other tools
- **Implementation**: Higher-order tool functions
- **Expected**: Nested tool execution
- **Validation**: Composition works correctly

#### Test 9.2: Tool Middleware
- **Purpose**: Intercept tool execution
- **Implementation**: Logging, metrics, auth middleware
- **Expected**: Middleware executed in order
- **Validation**: Side effects from middleware

#### Test 9.3: Dynamic Tool Generation
- **Purpose**: Generate tools at runtime
- **Implementation**: Tools from configuration/database
- **Expected**: Tools created dynamically
- **Validation**: Generated tools functional

#### Test 9.4: Tool Versioning
- **Purpose**: Handle multiple tool versions
- **Implementation**: v1, v2 of same tool
- **Expected**: Version selection works
- **Validation**: Correct version executed

### 10. Performance Tests

#### Test 10.1: Tool Registration Speed
- **Purpose**: Measure registration overhead
- **Implementation**: Register 100 tools
- **Expected**: < 100ms total time
- **Metrics**: Time per tool registration

#### Test 10.2: Schema Caching
- **Purpose**: Verify schema generation cached
- **Implementation**: Repeated schema requests
- **Expected**: First slow, rest fast
- **Metrics**: Cache hit rate

#### Test 10.3: Concurrent Tool Execution
- **Purpose**: Parallel tool execution performance
- **Implementation**: 10 tools called concurrently
- **Expected**: Parallel faster than sequential
- **Metrics**: Execution time comparison

#### Test 10.4: Large Parameter Handling
- **Purpose**: Tools with large inputs/outputs
- **Implementation**: MB-sized parameters
- **Expected**: Handles gracefully
- **Metrics**: Memory usage, time

## Test Data Requirements

### Tool Functions
```python
# Simple calculator tools
def add(x: float, y: float) -> float
def multiply(x: float, y: float) -> float

# Data access tools
async def get_user(user_id: str) -> User
async def search_products(query: str, limit: int = 10) -> List[Product]

# External API tools
def weather_api(city: str) -> WeatherData
def stock_price(symbol: str) -> float

# File system tools
def read_file(path: str) -> str
def write_file(path: str, content: str) -> bool
```

### Dependency Types
```python
@dataclass
class TestDeps:
    database: DatabaseConnection
    api_client: APIClient
    config: AppConfig
    user: Optional[User] = None
```

## Integration Test Scenarios

### Scenario 1: Customer Support Bot
- Register FAQ search, ticket creation, user lookup tools
- ReAct module handles customer query
- Tools called based on query type
- Validate correct tool sequence and response

### Scenario 2: Data Analysis Pipeline
- Register data fetch, transform, visualize tools
- Chain tools for end-to-end analysis
- Validate data flows correctly through pipeline

### Scenario 3: Code Generation Assistant
- Register file read/write, test execution tools
- Generate code, save to file, run tests
- Validate generated code works

## Error Scenarios

### Must Handle
- Tool not found
- Invalid parameters
- Tool execution failure
- Timeout during execution
- Dependency injection failure
- Schema generation failure
- Network errors (MCP)

## Performance Benchmarks

### Target Metrics
- Tool registration: < 1ms per tool
- Schema generation: < 10ms first time
- Schema cache lookup: < 0.1ms
- Tool execution overhead: < 5ms
- Concurrent execution: Linear scaling to 10 tools

## Provider Compatibility Matrix

| Feature | Anthropic | OpenAI | Google |
|---------|-----------|---------|---------|
| Basic tools | ✅ | ✅ | ✅ |
| Parallel calls | ✅ | ✅ | ⚠️ |
| Streaming + tools | ✅ | ✅ | ✅ |
| Error in tool | ✅ | ✅ | ✅ |
| Tool retries | ✅ | ✅ | ✅ |

## Implementation Priority

1. **Critical**: Basic registration, execution, schema generation
2. **High**: Dependency injection, ReAct integration, error handling
3. **Medium**: MCP support, provider-specific features
4. **Low**: Advanced patterns, performance optimization

## Validation Criteria

All tests must:
- Run with real models (no mocks for integration tests)
- Complete within timeout (30s for most, 60s for complex)
- Produce deterministic results where possible
- Include proper error handling
- Clean up resources after execution
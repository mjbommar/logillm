# Task 005: Multimodal Types

## Objective
Implement Image, Audio, Video, Document types for multimodal signature support.

## Requirements from Design Doc (Section 3.6 & FR-1.4)
- Support Image, Audio, Video, Document types in signatures
- Support Tool/function specifications
- Support conversation History type
- Loading from paths, URLs, base64, raw bytes
- Integration with pydantic-ai message types
- Proper serialization and metadata handling

## Implementation Checklist

### Core Types Module

- [ ] Create `logillm/core/types.py` for multimodal types

- [ ] Define base MediaType class for common functionality

- [ ] Implement proper dataclass/Pydantic model structure

- [ ] Add metadata support for all types

### Image Type

- [ ] Implement Image dataclass with data, format, metadata fields

- [ ] Add from_path() class method for file loading

- [ ] Add from_url() class method for URL loading

- [ ] Add from_base64() class method for base64 strings

- [ ] Add to_pydantic_ai() method for conversion

- [ ] Support common formats (JPEG, PNG, WebP, GIF)

- [ ] Add size and format validation

### Audio Type

- [ ] Implement Audio dataclass similar to Image

- [ ] Support common formats (MP3, WAV, FLAC, OGG)

- [ ] Add duration and sample_rate metadata

- [ ] Implement loading methods (path, URL, base64)

- [ ] Add to_pydantic_ai() conversion

### Video Type

- [ ] Implement Video dataclass with format support

- [ ] Support common formats (MP4, WebM, AVI, MOV)

- [ ] Add duration, resolution metadata

- [ ] Implement loading methods

- [ ] Add frame extraction capabilities if needed

### Document Type

- [ ] Implement Document dataclass for text documents

- [ ] Support formats (PDF, DOC, TXT, MD, HTML)

- [ ] Add text extraction capabilities

- [ ] Store original format and extracted text

- [ ] Add metadata like page count, word count

### Tool Type

- [ ] Implement Tool dataclass for function specifications

- [ ] Support function signature extraction

- [ ] Add parameter and return type definitions

- [ ] Include documentation and examples

- [ ] Support async function definitions

### History Type

- [ ] Implement History type for conversation context

- [ ] Support message threading and ordering

- [ ] Add role-based message classification

- [ ] Support message metadata and timestamps

- [ ] Enable conversation serialization

### Serialization Support

- [ ] Add proper JSON encoders for all types

- [ ] Handle binary data serialization (base64)

- [ ] Support metadata preservation

- [ ] Add size limits and validation

- [ ] Implement secure serialization (exclude sensitive data)

### Pydantic-AI Integration

- [ ] Convert Image to pydantic_ai.messages.Image

- [ ] Convert Audio to pydantic_ai.messages.Audio

- [ ] Map other types to appropriate pydantic-ai types

- [ ] Handle media type and format conversion

- [ ] Preserve metadata during conversion

## Test Requirements

### Unit Tests (`tests/unit/modules/types/test_multimodal_types.py`)
- Test Image creation from various sources
- Test Audio creation and format handling
- Test Video creation and metadata
- Test Document text extraction
- Test Tool function specification
- Test History conversation management
- Test serialization/deserialization
- Test pydantic-ai conversion

### Loading Tests
- Test file path loading (with test assets)
- Test URL loading (with mock responses)
- Test base64 loading and encoding
- Test error handling for invalid formats
- Test validation of file sizes and types

### Format Support Tests
- Test all supported image formats
- Test all supported audio formats
- Test all supported video formats
- Test document format parsing
- Test format detection and validation

### Integration Tests
- Test with signature field types
- Test in signature parsing
- Test with pydantic-ai agents
- Test performance with large media files

## Dependencies
- Pillow (for image processing)
- httpx (for URL loading)
- base64, io (for data handling)
- mimetypes (for format detection)
- pathlib (for file operations)
- pydantic-ai message types (for conversion)

## Files to Create/Modify
1. `logillm/core/types.py` - Main multimodal types implementation
2. `logillm/core/__init__.py` - Export multimodal types
3. `tests/unit/modules/types/test_multimodal_types.py` - Unit tests
4. `tests/resources/media/` - Test assets directory
5. Update signature parser to handle multimodal types

## Acceptance Criteria
- [x] All multimodal types create and serialize correctly
- [x] Loading from paths, URLs, base64 works reliably
- [x] Format detection and validation functions properly
- [x] Pydantic-ai conversion maintains data integrity
- [x] Metadata preservation throughout operations
- [x] Performance acceptable for typical media files
- [x] Error handling for unsupported formats
- [x] Security considerations for file loading
- [x] Type hints complete and accurate
- [x] No deprecation warnings
- [x] Thread-safe operations
- [x] Comprehensive documentation with examples

## Implementation Status
**COMPLETED**: 2025-09-25

### Implementation Summary
Successfully implemented comprehensive multimodal types system including:
- **MediaType** base class with common functionality for all media types
- **Image** type supporting JPEG, PNG, WebP, GIF formats
- **Audio** type supporting MP3, WAV, FLAC, OGG formats
- **Video** type supporting MP4, WebM, AVI, MOV formats
- **Document** type for text documents (TXT, MD, HTML, PDF)
- **Tool** type for function specifications with parameter extraction
- **History** type for conversation context management
- All types support loading from paths, URLs, and base64
- Proper serialization/deserialization with to_dict/from_dict methods
- Pydantic-AI compatibility through to_pydantic_ai() methods
- Security validations for path traversal and URL schemes
- Size limits enforced on media data

### Tests Passed
- 51 unit tests covering all multimodal types
- Performance tests validate fast creation and encoding
- Security tests for path traversal and URL validation
- Integration tests with signature system
- 91% code coverage in types module
- Zero deprecation warnings

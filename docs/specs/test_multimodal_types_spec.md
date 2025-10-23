# Test Specification: Multimodal Types Integration

## Objective
Ensure LogiLLM multimodal types properly integrate with pydantic-ai's URL-based approach for media content.

## Background
- pydantic-ai uses URL-based types (ImageUrl, AudioUrl, etc.) for multimodal content
- LogiLLM currently stores binary data directly in MediaType classes
- Need to bridge the gap between LogiLLM's data-holding approach and pydantic-ai's URL approach

## Test Requirements

### 1. Image Type Integration Tests

#### Test: Image Creation and Conversion
```python
def test_image_creation_and_pydantic_conversion():
    """Test that Image type can be created and converted to pydantic-ai format."""
    # Given: An image file path
    # When: Creating an Image instance
    # Then: Should create successfully
    # And: Should convert to pydantic_ai.messages.ImageUrl when needed
```

#### Test: Image URL Support
```python
def test_image_from_url():
    """Test loading images from URLs."""
    # Given: A valid image URL
    # When: Creating Image from URL
    # Then: Should fetch and store image data
    # And: Should preserve original URL for pydantic-ai compatibility
```

#### Test: Image Base64 Support
```python
def test_image_from_base64():
    """Test loading images from base64 strings."""
    # Given: A base64-encoded image string
    # When: Creating Image from base64
    # Then: Should decode and store image data
    # And: Should be convertible to URL format for pydantic-ai
```

#### Test: Image Format Validation
```python
def test_image_format_validation():
    """Test that only supported image formats are accepted."""
    # Given: Various image formats (JPEG, PNG, WebP, GIF, BMP)
    # When: Creating Image instances
    # Then: Supported formats should succeed
    # And: Unsupported formats should raise ValueError
```

### 2. Audio Type Integration Tests

#### Test: Audio Creation and Conversion
```python
def test_audio_creation_and_pydantic_conversion():
    """Test that Audio type can be created and converted to pydantic-ai format."""
    # Given: An audio file path
    # When: Creating an Audio instance
    # Then: Should create successfully
    # And: Should convert to pydantic_ai.messages.AudioUrl when needed
```

#### Test: Audio Format Support
```python
def test_audio_format_support():
    """Test supported audio formats."""
    # Given: Various audio formats (MP3, WAV, FLAC, OGG, AAC)
    # When: Creating Audio instances
    # Then: Supported formats should succeed
    # And: Format metadata should be preserved
```

### 3. Video Type Integration Tests

#### Test: Video Creation and Conversion
```python
def test_video_creation_and_pydantic_conversion():
    """Test that Video type can be created and converted to pydantic-ai format."""
    # Given: A video file path
    # When: Creating a Video instance
    # Then: Should create successfully
    # And: Should convert to pydantic_ai.messages.VideoUrl when needed
```

### 4. Document Type Integration Tests

#### Test: Document Creation and Conversion
```python
def test_document_creation_and_pydantic_conversion():
    """Test that Document type can be created and converted to pydantic-ai format."""
    # Given: A document file path (PDF, DOC, TXT, etc.)
    # When: Creating a Document instance
    # Then: Should create successfully
    # And: Should convert to pydantic_ai.messages.DocumentUrl when needed
```

### 5. Signature Integration Tests

#### Test: Multimodal Field in Signature
```python
def test_signature_with_multimodal_fields():
    """Test that signatures can use multimodal types as fields."""
    # Given: A signature with Image, Audio input fields
    # When: Creating signature instance
    # Then: Should accept multimodal inputs
    # And: Should convert properly for pydantic-ai agent
```

#### Test: Adapter Multimodal Handling
```python
def test_adapter_converts_multimodal_signatures():
    """Test SignatureAdapter handles multimodal signatures correctly."""
    # Given: A signature with multimodal fields
    # When: Converting to pydantic-ai agent
    # Then: Should create agent successfully
    # And: Multimodal fields should be properly configured
```

### 6. URL Preservation Tests

#### Test: URL Tracking
```python
def test_url_preservation_for_pydantic_ai():
    """Test that original URLs are preserved for pydantic-ai compatibility."""
    # Given: Media loaded from URL
    # When: Converting to pydantic-ai format
    # Then: Original URL should be available
    # And: Should use URL instead of data when possible
```

### 7. Size and Performance Tests

#### Test: Large File Handling
```python
def test_large_media_file_handling():
    """Test handling of large media files."""
    # Given: A large media file (>10MB)
    # When: Creating media type instance
    # Then: Should handle efficiently
    # And: Should respect max_size limits
```

#### Test: Memory Efficiency
```python
def test_memory_efficiency_with_urls():
    """Test that URL-based media doesn't load data unnecessarily."""
    # Given: Media from URL
    # When: force_download=False
    # Then: Should not download data
    # And: Should pass URL directly to pydantic-ai
```

## Acceptance Criteria

1. All multimodal types (Image, Audio, Video, Document) can be created from:
   - File paths
   - URLs
   - Base64 strings
   - Raw bytes

2. All types can convert to pydantic-ai message types:
   - Image → ImageUrl
   - Audio → AudioUrl
   - Video → VideoUrl
   - Document → DocumentUrl

3. URL-based media preserves original URLs for efficiency

4. Binary data is only loaded when necessary

5. Format validation works correctly

6. Size limits are enforced

7. SignatureAdapter properly handles multimodal signatures

8. No performance regression for non-multimodal signatures

## Test Data Requirements

- Sample images in various formats (JPEG, PNG, WebP, GIF)
- Sample audio files (MP3, WAV, etc.)
- Sample video files (MP4, WebM, etc.)
- Sample documents (PDF, TXT, MD)
- Test URLs for each media type
- Base64-encoded samples

## Performance Benchmarks

- Media type creation: < 1ms
- URL validation: < 10ms
- Base64 decoding: < 5ms for small files
- Pydantic-ai conversion: < 1ms
"""
LogiLLM v3 Signature Decorator

@signature decorator for progressive enhancement of functions and classes.
Provides clean, Pythonic way to add signature metadata to existing code.
"""

from __future__ import annotations

import functools
import inspect
from typing import Any, Callable, TypeVar, cast, overload

from .base import DynamicSignature
from .parser import parse_function_signature, parse_signature_string

F = TypeVar("F", bound=Callable[..., Any])
T = TypeVar("T")


@overload
def signature(sig: str) -> Callable[[F], F]: ...


@overload
def signature(
    *,
    instructions: str | None = None,
    examples: list[dict[str, Any]] | None = None,
    metadata: dict[str, Any] | None = None,
) -> Callable[[F], F]: ...


@overload
def signature(func: F) -> F: ...


def signature(
    sig_or_func: str | F | None = None,
    *,
    instructions: str | None = None,
    examples: list[dict[str, Any]] | None = None,
    metadata: dict[str, Any] | None = None,
    custom_types: dict[str, type] | None = None,
) -> F | Callable[[F], F]:
    """
    Signature decorator for progressive enhancement.

    Usage:
        @signature("classify(text: str) -> sentiment: str")
        def classify_text(text): ...

        @signature(instructions="Classify sentiment", examples=[...])
        def classify_text(text: str) -> str: ...

        @signature
        def classify_text(text: str) -> str: ...
    """

    def decorator(func_or_class: F) -> F:
        sig_string = sig_or_func if isinstance(sig_or_func, str) else None
        if inspect.isclass(func_or_class):
            # Cast to satisfy type checker: we return the same type F
            return cast(
                F,
                _enhance_class(
                    func_or_class, sig_string, instructions, examples, metadata, custom_types
                ),
            )
        else:
            return cast(
                F,
                _enhance_function(
                    func_or_class, sig_string, instructions, examples, metadata, custom_types
                ),
            )

    # Handle different call patterns
    if sig_or_func is None:
        return decorator
    elif isinstance(sig_or_func, str):
        return decorator
    elif callable(sig_or_func):
        # When used as bare @signature decorator, sig_or_func is the function itself
        # So we need to enhance it with no signature string
        if inspect.isclass(sig_or_func):
            return cast(
                F, _enhance_class(sig_or_func, None, instructions, examples, metadata, custom_types)
            )
        else:
            return cast(
                F,
                _enhance_function(
                    sig_or_func, None, instructions, examples, metadata, custom_types
                ),
            )
    else:
        raise TypeError(f"Invalid signature decorator usage: {sig_or_func}")


def _enhance_function(
    func: Callable,
    sig_string: str | None,
    instructions: str | None,
    examples: list[dict[str, Any]] | None,
    metadata: dict[str, Any] | None,
    custom_types: dict[str, type] | None,
) -> Callable:
    """Enhance a function with signature information."""

    # Create signature
    if sig_string:
        sig = parse_signature_string(sig_string, custom_types)
        # Use explicit instructions or function docstring
        if instructions:
            sig.instructions = instructions
        elif func.__doc__:
            sig.instructions = func.__doc__.strip()
    else:
        sig = parse_function_signature(func)
        if instructions:
            sig.instructions = instructions

    # Add examples if provided
    if examples:
        for example in examples:
            if "input" in example and "output" in example:
                sig.add_example(**example["input"], **example["output"])

    # Store metadata on the signature
    if metadata:
        for key, value in metadata.items():
            setattr(sig, f"_meta_{key}", value)

    # Store signature on the function
    func.__signature_spec__ = sig

    # Add convenience methods
    func.get_signature = lambda: sig
    func.validate_inputs = sig.validate_inputs
    func.validate_outputs = sig.validate_outputs

    # Wrap function
    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        return func(*args, **kwargs)

    # Copy signature metadata to wrapper
    wrapper.__signature_spec__ = sig
    wrapper.get_signature = lambda: sig
    wrapper.validate_inputs = sig.validate_inputs
    wrapper.validate_outputs = sig.validate_outputs

    return wrapper


def _enhance_class(
    cls: type[T],
    sig_string: str | None,
    instructions: str | None,
    examples: list[dict[str, Any]] | None,
    metadata: dict[str, Any] | None,
    custom_types: dict[str, type] | None,
) -> type[T]:
    """Enhance a class with signature information."""

    # Find method to enhance
    target_method = None
    # Only consider __call__ if defined on the class itself
    if "__call__" in cls.__dict__:
        target_method = "__call__"
    elif hasattr(cls, "__init__") and "__init__" in cls.__dict__:
        # Only use __init__ if it's defined in this class, not inherited
        target_method = "__init__"
    else:
        raise ValueError(
            f"Cannot apply signature to class {cls.__name__}: no suitable method found"
        )

    original_method = getattr(cls, target_method)

    # Create signature
    if sig_string:
        sig = parse_signature_string(sig_string, custom_types)
        if instructions:
            sig.instructions = instructions
    else:
        sig = parse_function_signature(original_method)
        if instructions:
            sig.instructions = instructions

    # Add examples if provided
    if examples:
        for example in examples:
            if "input" in example and "output" in example:
                sig.add_example(**example["input"], **example["output"])

    # Store metadata on the signature
    if metadata:
        for key, value in metadata.items():
            setattr(sig, f"_meta_{key}", value)

    # Store signature on the class
    cls.__signature_spec__ = sig

    # Add convenience methods to class
    cls.get_signature = classmethod(lambda c: sig)
    cls.validate_inputs = staticmethod(sig.validate_inputs)
    cls.validate_outputs = staticmethod(sig.validate_outputs)

    return cls


def get_signature(obj: Any) -> DynamicSignature | None:
    """Get the signature from a decorated function or class."""
    # Check for explicit signature attribute
    if hasattr(obj, "__signature_spec__"):
        return obj.__signature_spec__

    # Check class for signature
    if hasattr(obj, "__class__") and hasattr(obj.__class__, "__signature_spec__"):
        return obj.__class__.__signature_spec__

    # Try to infer from function/method only if it has type annotations
    if callable(obj) and not inspect.isclass(obj):
        try:
            # Only parse if the function has type hints (not just docstring)
            sig = inspect.signature(obj)
            has_annotations = any(
                param.annotation != param.empty for param in sig.parameters.values()
            )
            has_return_annotation = sig.return_annotation != sig.empty

            if has_annotations or has_return_annotation:
                return parse_function_signature(obj)
        except Exception:
            pass

    return None


def has_signature(obj: Any) -> bool:
    """Check if an object has signature information."""
    return get_signature(obj) is not None


def enhance_existing(obj: Any, sig_string: str, **kwargs) -> Any:
    """Add signature to an existing function or class without decorator syntax."""
    # Extract known parameters with defaults
    instructions = kwargs.get("instructions", None)
    examples = kwargs.get("examples", None)
    metadata = kwargs.get("metadata", None)
    custom_types = kwargs.get("custom_types", None)

    if inspect.isclass(obj):
        return _enhance_class(obj, sig_string, instructions, examples, metadata, custom_types)
    else:
        return _enhance_function(obj, sig_string, instructions, examples, metadata, custom_types)


def signature_info(obj: Any) -> dict[str, Any]:
    """Get comprehensive signature information for debugging."""
    sig = get_signature(obj)

    info = {
        "has_signature": sig is not None,
        "object_type": type(obj).__name__,
        "is_callable": callable(obj),
        "is_class": inspect.isclass(obj),
    }

    if sig:
        info.update(
            {
                "signature_str": str(sig),
                "input_fields": list(sig.get_input_fields().keys()),
                "output_fields": list(sig.get_output_fields().keys()),
                "instructions": sig.instructions,
                "metadata": {k[6:]: v for k, v in vars(sig).items() if k.startswith("_meta_")},
                "num_examples": len(getattr(sig, "_examples", [])),
            }
        )

    return info


# Convenience aliases
sig = signature
enhance = signature


__all__ = [
    "signature",
    "sig",
    "enhance",
    "get_signature",
    "has_signature",
    "enhance_existing",
    "signature_info",
]

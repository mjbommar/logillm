"""
LogiLLM v3 Signature System - Base Classes

Pure Pydantic-based signature system using regular BaseModel.
Focuses on developer ergonomics and natural Python patterns.
"""

from __future__ import annotations

from typing import Any, NoReturn, get_type_hints
from typing import Union as TypingUnion

from pydantic import BaseModel, Field

from .fields import analyze_type_annotation, get_field_info, is_input_field, is_output_field


class Signature(BaseModel):
    """
    Pure Pydantic signature class.

    This is the main signature class that users will interact with.
    It's a regular Pydantic BaseModel that can be used directly or
    created dynamically from string patterns.

    Examples:
        ```python
        # Direct class definition
        class MySignature(Signature):
            text: str = Input(description="Input text")
            summary: str = Output(description="Generated summary")

        # Or created dynamically
        sig = create_signature("classify(text: str) -> sentiment: str")
        ```
    """

    # Signature metadata
    instructions: str | None = Field(None, description="Instructions for this signature")

    model_config = {
        "extra": "forbid",
        "validate_assignment": True,
        "use_enum_values": True,
        "arbitrary_types_allowed": True,
        "str_strip_whitespace": True,
        "validate_default": False,  # Don't validate fields during signature creation
    }

    def __init__(self, **data: Any) -> None:
        # For signatures, we don't want to validate the fields during creation
        # Only validate when explicitly calling validate methods

        # Get all defined fields for this signature class
        signature_fields = {
            name for name, info in self.__class__.model_fields.items() if name != "instructions"
        }

        # Set signature fields to None without validation
        signature_data = dict.fromkeys(signature_fields)

        # Add metadata fields (like instructions)
        metadata_fields = {k: v for k, v in data.items() if k in ["instructions"]}

        # Ensure instructions is always set (default to None if not provided)
        if "instructions" not in metadata_fields:
            metadata_fields["instructions"] = None

        # Combine and initialize
        all_data = {**signature_data, **metadata_fields}

        # Initialize without validation using model_validate with no validation
        self.__dict__.update(all_data)
        self.__pydantic_fields_set__ = set(metadata_fields.keys())
        self.__pydantic_extra__: dict[str, Any] = {}

    def get_input_fields(self) -> dict[str, Any]:
        """
        Get all input fields with their type information.

        Returns:
            Dictionary mapping field names to their field info
        """
        input_fields = {}

        for field_name, field_info in self.__class__.model_fields.items():
            if field_name == "instructions":  # Skip metadata fields
                continue

            # Check if explicitly marked as input
            if is_input_field(field_info):
                # Get type from model annotation
                type_hints = get_type_hints(self.__class__)
                field_type = type_hints.get(field_name, str)
                type_info = analyze_type_annotation(field_type)

                # Determine required semantics: Optional[...] implies not required
                required = field_info.is_required()
                if type_info.get("is_optional"):
                    required = False

                default_val = None if field_info.is_required() else field_info.default
                input_fields[field_name] = {
                    "type": field_type,
                    "type_info": type_info,
                    "field_info": field_info,
                    "logillm_info": get_field_info(field_info),
                    "description": field_info.description,
                    "required": required,
                    "default": default_val,
                }
            # Fallback: treat fields with input-like names as inputs if not marked
            elif not is_output_field(field_info) and field_name in (
                "prompt",
                "query",
                "question",
                "input",
                "text",
                "message",
                "context",
                "topic",
                "request",
            ):
                # Get type from model annotation
                type_hints = get_type_hints(self.__class__)
                field_type = type_hints.get(field_name, str)
                type_info = analyze_type_annotation(field_type)

                # Determine required semantics: Optional[...] implies not required
                required = field_info.is_required()
                if type_info.get("is_optional"):
                    required = False

                default_val = None if field_info.is_required() else field_info.default
                input_fields[field_name] = {
                    "type": field_type,
                    "type_info": type_info,
                    "field_info": field_info,
                    "logillm_info": None,  # No explicit LogiLLM metadata
                    "description": field_info.description,
                    "required": required,
                    "default": default_val,
                }

        return input_fields

    def get_output_fields(self) -> dict[str, Any]:
        """
        Get all output fields with their type information.

        Returns:
            Dictionary mapping field names to their field info
        """
        output_fields = {}

        for field_name, field_info in self.__class__.model_fields.items():
            if field_name == "instructions":  # Skip metadata fields
                continue

            # Check if explicitly marked as output
            if is_output_field(field_info):
                # Get type from model annotation
                type_hints = get_type_hints(self.__class__)
                field_type = type_hints.get(field_name, str)
                type_info = analyze_type_annotation(field_type)

                # Determine required semantics: Optional[...] implies not required
                required = field_info.is_required()
                if type_info.get("is_optional"):
                    required = False

                default_val = None if field_info.is_required() else field_info.default
                output_fields[field_name] = {
                    "type": field_type,
                    "type_info": type_info,
                    "field_info": field_info,
                    "logillm_info": get_field_info(field_info),
                    "description": field_info.description,
                    "required": required,
                    "default": default_val,
                }
            # Fallback: treat fields not explicitly marked as input as outputs
            elif not is_input_field(field_info) and field_name not in (
                "prompt",
                "query",
                "question",
                "input",
                "text",
                "message",
                "context",
                "topic",
                "request",
            ):
                # Get type from model annotation
                type_hints = get_type_hints(self.__class__)
                field_type = type_hints.get(field_name, str)
                type_info = analyze_type_annotation(field_type)

                # Determine required semantics: Optional[...] implies not required
                required = field_info.is_required()
                if type_info.get("is_optional"):
                    required = False

                default_val = None if field_info.is_required() else field_info.default
                output_fields[field_name] = {
                    "type": field_type,
                    "type_info": type_info,
                    "field_info": field_info,
                    "logillm_info": None,  # No explicit LogiLLM metadata
                    "description": field_info.description,
                    "required": required,
                    "default": default_val,
                }

        return output_fields

    def get_all_fields(self) -> dict[str, Any]:
        """Get all LogiLLM fields (both input and output)."""
        return {**self.get_input_fields(), **self.get_output_fields()}

    def validate_inputs(self, *, coerce: bool = True, **inputs: Any) -> dict[str, Any]:
        """
        Validate input values against input field specifications.

        Args:
            **inputs: Input values to validate

        Returns:
            Validated input values

        Raises:
            ValidationError: If validation fails
        """
        input_fields = self.get_input_fields()
        return self._validate_against_fields(inputs, input_fields, "input", coerce=coerce)

    def validate_outputs(self, *, coerce: bool = True, **outputs: Any) -> dict[str, Any]:
        """
        Validate output values against output field specifications.

        Args:
            **outputs: Output values to validate

        Returns:
            Validated output values

        Raises:
            ValidationError: If validation fails
        """
        output_fields = self.get_output_fields()
        return self._validate_against_fields(outputs, output_fields, "output", coerce=coerce)

    def _validate_against_fields(
        self,
        values: dict[str, Any],
        field_specs: dict[str, Any],
        field_category: str,
        *,
        coerce: bool = True,
    ) -> dict[str, Any]:
        """Internal validation logic using Pydantic's validation."""

        # Simple validation approach - just check types and requirements
        validated = {}
        errors = []

        for field_name, spec in field_specs.items():
            if field_name not in values:
                if spec["required"]:
                    # Required field with no provided value
                    errors.append(f"Required {field_category} field '{field_name}' is missing")
                else:
                    # Optional field: use provided default (may be None)
                    validated[field_name] = spec.get("default", None)
            else:
                # Field is provided - do basic type checking
                value = values[field_name]
                try:
                    # Basic type validation
                    expected_type = spec["type"]
                    type_info = spec.get("type_info") or analyze_type_annotation(expected_type)

                    def _coerce_simple(t: Any, v: Any) -> Any:
                        if t is str:
                            return (
                                str(v)
                                if coerce or isinstance(v, str)
                                else (_raise(TypeError("expected string")))
                            )
                        if t is int:
                            if coerce:
                                return int(v)
                            # strict: reject bool masquerading as int
                            if type(v) is int:
                                return v
                            raise TypeError("expected int")
                        if t is float:
                            if coerce:
                                return float(v)
                            # strict: allow int for float
                            if isinstance(v, (int, float)) and type(v) is not bool:
                                return float(v)
                            raise TypeError("expected float")
                        if t is bool:
                            if isinstance(v, bool):
                                return v
                            if coerce and isinstance(v, str):
                                return v.lower() in ("true", "1", "yes", "on")
                            if coerce:
                                return bool(v)
                            raise TypeError("expected bool")
                        if t is bytes:
                            if isinstance(v, bytes):
                                return v
                            if coerce and isinstance(v, str):
                                return v.encode("utf-8")
                            if coerce:
                                return bytes(v)
                            raise TypeError("expected bytes")
                        # Fallback: return as-is
                        return v

                    def _raise(err: Exception) -> NoReturn:
                        raise err

                    # Handle Union/Optional types explicitly
                    if type_info.get("origin") is TypingUnion:
                        union_args = list(type_info.get("args") or [])
                        allows_none = any(a is type(None) for a in union_args)
                        non_none = [a for a in union_args if a is not type(None)]
                        if value is None and allows_none:
                            validated[field_name] = None
                        else:
                            matched = False
                            last_err: Exception | None = None
                            for a in non_none:
                                try:
                                    validated[field_name] = _coerce_simple(a, value)
                                    matched = True
                                    break
                                except Exception as e:  # noqa: BLE001
                                    last_err = e
                                    continue
                            if not matched:
                                if last_err:
                                    raise last_err
                                raise TypeError(
                                    f"value does not match any allowed types: {non_none}"
                                )
                    else:
                        validated[field_name] = _coerce_simple(expected_type, value)
                except (ValueError, TypeError) as e:
                    errors.append(f"Invalid {field_category} field '{field_name}': {e}")

        if errors:
            from ...exceptions import DataValidationError

            raise DataValidationError(f"Validation failed: {'; '.join(errors)}")

        return validated

    def add_example(self, **example: Any) -> None:
        """
        Add an example to this signature.

        Args:
            **example: Example data with both input and output values
        """
        # Separate inputs and outputs
        input_fields = set(self.get_input_fields().keys())
        output_fields = set(self.get_output_fields().keys())

        inputs = {k: v for k, v in example.items() if k in input_fields}
        outputs = {k: v for k, v in example.items() if k in output_fields}

        # Validate the example
        self.validate_inputs(**inputs)
        self.validate_outputs(**outputs)

        # Store in metadata (we'll enhance this later with proper example management)
        if not hasattr(self, "_examples"):
            self._examples = []
        self._examples.append({"input": inputs, "output": outputs})

    def to_dict(self) -> dict[str, Any]:
        """Convert signature to dictionary representation."""
        return {
            "class_name": self.__class__.__name__,
            "instructions": self.instructions,
            "input_fields": {
                name: {
                    "type": str(info["type"]),
                    "description": info["description"],
                    "required": info["required"],
                    "default": info["default"],
                }
                for name, info in self.get_input_fields().items()
            },
            "output_fields": {
                name: {
                    "type": str(info["type"]),
                    "description": info["description"],
                    "required": info["required"],
                    "default": info["default"],
                }
                for name, info in self.get_output_fields().items()
            },
            "examples": getattr(self, "_examples", []),
        }

    def __str__(self) -> str:
        """String representation showing the signature structure."""
        input_fields = self.get_input_fields()
        output_fields = self.get_output_fields()

        # Build input part
        input_parts = []
        for name, info in input_fields.items():
            type_name = getattr(info["type"], "__name__", str(info["type"]))
            input_parts.append(f"{name}: {type_name}")

        # Build output part
        output_parts = []
        for name, info in output_fields.items():
            type_name = getattr(info["type"], "__name__", str(info["type"]))
            output_parts.append(f"{name}: {type_name}")

        input_str = ", ".join(input_parts) if input_parts else ""
        output_str = ", ".join(output_parts) if output_parts else ""

        # Check if we have a stored method name from parsing
        method_name = getattr(self, "_method_name", None)
        syntax_style = getattr(self, "_syntax_style", None)

        # Use function-style representation if we have both inputs and outputs
        if input_str and output_str:
            # If we have a stored method name from parsing, use it
            if method_name and syntax_style == "method":
                return f"{method_name}({input_str}) -> {output_str}"

            # Fall back to class-based method name extraction
            class_name = self.__class__.__name__
            if class_name != "Signature" and not class_name.startswith("Dynamic"):
                derived_method_name = class_name.lower().replace("signature", "")
                if derived_method_name:
                    return f"{derived_method_name}({input_str}) -> {output_str}"

            return f"({input_str}) -> {output_str}"
        elif output_str:
            return f"() -> {output_str}"
        elif input_str:
            return f"({input_str}) -> ?"
        else:
            return "() -> ()"

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({str(self)})"

    # ------------------------------------------------------------------
    # Convenience: create a new signature class with preset instructions
    # ------------------------------------------------------------------
    @classmethod
    def with_instructions(cls, instructions: str) -> type[Signature]:
        """
        Create a new signature class with default instructions.

        Plain-English behavior:
        - Returns a new class (subclass of this signature) that keeps the same
          fields but sets a default instruction string that providers can use
          to build a system prompt.
        - Useful for v2/DSPy parity in examples without mutating the original
          signature class.

        The new class name is suffixed with "WithInstructions" for clarity.
        """
        from typing import Optional

        from pydantic import Field, create_model

        # Create a new Pydantic model inheriting from the original class,
        # overriding the instructions field default.
        new_name = f"{cls.__name__}WithInstructions"
        NewSig = create_model(
            new_name,
            __base__=cls,
            # Override default for instructions while keeping Optional[str]
            instructions=(
                Optional[str],
                Field(default=instructions, description="Instructions for this signature"),
            ),
        )

        # Preserve docstring if available for better tooling clarity
        try:
            NewSig.__doc__ = cls.__doc__
        except Exception:
            pass

        return NewSig

    # ------------------------------------------------------------------
    # DSPy-like ergonomics: update fields, insert/delete, equals, dump/load
    # ------------------------------------------------------------------
    @classmethod
    def _fields_dict(cls) -> dict[str, tuple[type[Any], Field]]:
        """Return an ordered mapping of field name -> (type, FieldInfo).

        Preserves declaration order and includes both input and output fields,
        excluding the metadata field 'instructions'.
        """
        from pydantic import Field as _Field

        out: dict[str, tuple[type[Any], _Field]] = {}
        annotations = get_type_hints(cls)
        for name, finfo in cls.model_fields.items():
            if name == "instructions":
                continue
            # Default to str if no explicit annotation
            py_type = annotations.get(name, str)
            out[name] = (py_type, finfo)
        return out

    @classmethod
    def _new_from_fields(
        cls,
        new_name: str,
        fields: list[tuple[str, type[Any], Field]],
        *,
        instructions: str | None = None,
    ) -> type[Signature]:
        """Create a new Signature subclass from explicit field tuples."""
        from typing import Optional

        from pydantic import Field as _Field
        from pydantic import create_model

        # Build kwargs for create_model: name -> (type, Field)
        model_fields: dict[str, tuple[type[Any], Field]] = {}
        for fname, ftype, finfo in fields:
            model_fields[fname] = (ftype, finfo)

        # Pull prior default instructions if not provided
        base_instructions = (
            instructions if instructions is not None else getattr(cls(), "instructions", None)
        )
        # Build kwargs in an order where instructions is appended last
        model_kwargs = dict(model_fields)
        model_kwargs["instructions"] = (
            Optional[str],
            _Field(default=base_instructions, description="Instructions for this signature"),
        )
        # Important: use the base Signature class so that the new class fields
        # are exactly those provided (no inheritance of prior fields).
        NewSig = create_model(new_name, __base__=Signature, **model_kwargs)
        return NewSig  # type: ignore[return-value]

    @classmethod
    def with_updated_fields(
        cls,
        name: str,
        type_: type[Any] | None = None,
        **updates: Any,
    ) -> type[Signature]:
        """Return a new Signature class with a field updated (type/metadata).

        Updates are applied to the underlying FieldInfo (e.g., description, alias,
        title, json_schema_extra via 'metadata' key).
        """
        fields = []
        for fname, (ftype, finfo) in cls._fields_dict().items():
            if fname == name:
                # Create a shallow copy of FieldInfo by reconstructing Field
                # using existing attributes but allowing overrides.
                desc = updates.pop("description", finfo.description)
                alias = updates.pop("alias", finfo.alias)
                title = updates.pop("title", finfo.title)
                metadata = dict(getattr(finfo, "json_schema_extra", {}) or {})
                # Allow nested 'metadata' updates to merge
                meta_update = updates.pop("metadata", None)
                if isinstance(meta_update, dict):
                    metadata.update(meta_update)

                new_field = Field(
                    default=finfo.default if not finfo.is_required() else ...,
                    description=desc,
                    alias=alias,
                    title=title,
                    json_schema_extra=metadata,
                )
                fields.append((fname, type_ or ftype, new_field))
            else:
                fields.append((fname, ftype, finfo))

        return cls._new_from_fields(
            f"{cls.__name__}WithUpdatedFields",
            fields,
            instructions=getattr(cls(), "instructions", None),
        )

    @classmethod
    def insert(
        cls,
        index: int,
        name: str,
        field: Field,
        type_: type[Any] | None = None,
    ) -> type[Signature]:
        """Insert a new field at a given position (input/output derived from metadata)."""
        current = list(cls._fields_dict().items())  # [(name, (type, finfo))]
        # Normalize index (support negative indexing like list.insert)
        if index < 0:
            index = max(0, len(current) + 1 + index)
        index = min(max(index, 0), len(current))

        # Default type to str if unspecified
        t = type_ or str
        # Create new ordered list
        new_fields: list[tuple[str, type[Any], Field]] = []
        for i, (fname, (ftype, finfo)) in enumerate(current):
            if i == index:
                new_fields.append((name, t, field))
            new_fields.append((fname, ftype, finfo))
        if index == len(current):
            new_fields.append((name, t, field))

        return cls._new_from_fields(
            f"{cls.__name__}Inserted",
            new_fields,
            instructions=getattr(cls(), "instructions", None),
        )

    @classmethod
    def append(cls, name: str, field: Field, type_: type[Any] | None = None) -> type[Signature]:
        """Append a new field to the end of the signature."""
        return cls.insert(-1, name, field, type_)

    @classmethod
    def prepend(cls, name: str, field: Field, type_: type[Any] | None = None) -> type[Signature]:
        """Prepend a new field to the start of the signature."""
        return cls.insert(0, name, field, type_)

    @classmethod
    def delete(cls, name: str) -> type[Signature]:
        """Return a new Signature class without the specified field."""
        new_fields = [
            (fname, ftype, finfo)
            for fname, (ftype, finfo) in cls._fields_dict().items()
            if fname != name
        ]
        return cls._new_from_fields(
            f"{cls.__name__}Deleted",
            new_fields,
            instructions=getattr(cls(), "instructions", None),
        )

    @classmethod
    def equals(cls, other: type[Signature]) -> bool:
        """Compare instructions and field shapes/metadata with another Signature type."""
        try:
            if getattr(cls(), "instructions", None) != getattr(other(), "instructions", None):
                return False
        except Exception:
            return False

        def _shape(sig: type[Signature]) -> list[tuple[str, Any, dict[str, Any], str | None]]:
            out: list[tuple[str, Any, dict[str, Any], str | None]] = []
            annotations = get_type_hints(sig)
            for fname, finfo in sig.model_fields.items():
                if fname == "instructions":
                    continue
                t = annotations.get(fname, str)
                meta = getattr(finfo, "json_schema_extra", {}) or {}
                out.append((fname, t, meta, finfo.description))
            return out

        return _shape(cls) == _shape(other)

    @classmethod
    def dump_state(cls) -> dict[str, Any]:
        """Dump a lightweight, portable description of the signature."""
        # Prefer explicit instructions; if absent, fall back to docstring (cleaned)
        instr = getattr(cls(), "instructions", None)
        if not instr and isinstance(getattr(cls, "__doc__", None), str):
            import inspect as _inspect

            instr = _inspect.cleandoc(getattr(cls, "__doc__", "") or "") or None
        state = {
            "instructions": instr,
            "fields": [],
        }
        annotations = get_type_hints(cls)
        for fname, finfo in cls.model_fields.items():
            if fname == "instructions":
                continue
            entry = {
                "name": fname,
                "type": getattr(
                    annotations.get(fname, str), "__name__", str(annotations.get(fname, str))
                ),
                "description": finfo.description,
                "is_input": is_input_field(finfo),
                "is_output": is_output_field(finfo),
                "alias": finfo.alias,
                "title": finfo.title,
            }
            state["fields"].append(entry)
        return state

    @classmethod
    def load_state(cls, state: dict[str, Any]) -> type[Signature]:
        """Load state by updating instructions and field descriptions where names match.

        This does not add/remove fields; it updates metadata for known fields.
        Returns a new Signature subclass with the updates applied.
        """
        updates_by_name = {
            f["name"]: f
            for f in (state or {}).get("fields", [])
            if isinstance(f, dict) and "name" in f
        }
        fields: list[tuple[str, type[Any], Field]] = []
        annotations = get_type_hints(cls)
        for fname, finfo in cls.model_fields.items():
            if fname == "instructions":
                continue
            desc = finfo.description
            alias = finfo.alias
            title = finfo.title
            if fname in updates_by_name:
                upd = updates_by_name[fname]
                desc = upd.get("description", desc)
                alias = upd.get("alias", alias)
                title = upd.get("title", title)
            new_field = Field(
                default=finfo.default if not finfo.is_required() else ...,
                description=desc,
                alias=alias,
                title=title,
                json_schema_extra=getattr(finfo, "json_schema_extra", {}) or {},
            )
            fields.append((fname, annotations.get(fname, str), new_field))

        new_instr = state.get("instructions", getattr(cls(), "instructions", None))
        return cls._new_from_fields(f"{cls.__name__}Loaded", fields, instructions=new_instr)


# Legacy support for the old dynamic signature approach
class DynamicSignature(Signature):
    """
    Dynamic signature that allows runtime field addition.

    This is for backward compatibility and cases where you need
    to build signatures programmatically at runtime.
    """

    # Optional metadata set by parsers/inspectors for nicer string rendering
    _method_name: str | None = None
    _function_name: str | None = None
    _syntax_style: str | None = None

    def __init__(self, **data: Any):
        # Initialize with dynamic field storage
        super().__init__(**{k: v for k, v in data.items() if k in ["instructions"]})
        self._dynamic_input_fields: dict[str, dict[str, Any]] = {}
        self._dynamic_output_fields: dict[str, dict[str, Any]] = {}

    def add_input_field(
        self,
        name: str,
        python_type: type[Any] = str,
        description: str | None = None,
        required: bool = True,
        default: Any = None,
        examples: list[Any] | None = None,
    ) -> None:
        """Add an input field dynamically."""
        self._dynamic_input_fields[name] = {
            "type": python_type,
            "description": description,
            "required": required,
            "default": default,
            "examples": examples or [],
        }

    def add_output_field(
        self,
        name: str,
        python_type: type[Any] = str,
        description: str | None = None,
        required: bool = True,
        default: Any = None,
        examples: list[Any] | None = None,
    ) -> None:
        """Add an output field dynamically."""
        self._dynamic_output_fields[name] = {
            "type": python_type,
            "description": description,
            "required": required,
            "default": default,
            "examples": examples or [],
        }

    def get_input_fields(self) -> dict[str, Any]:
        """Get input fields including dynamic ones."""
        # Start with static fields from parent
        fields = super().get_input_fields()

        # Add dynamic fields
        for name, info in self._dynamic_input_fields.items():
            fields[name] = {
                "type": info["type"],
                "type_info": analyze_type_annotation(info["type"]),
                "description": info["description"],
                "required": info["required"],
                "default": info["default"],
                "examples": info["examples"],
            }

        return fields

    def get_output_fields(self) -> dict[str, Any]:
        """Get output fields including dynamic ones."""
        # Start with static fields from parent
        fields = super().get_output_fields()

        # Add dynamic fields
        for name, info in self._dynamic_output_fields.items():
            fields[name] = {
                "type": info["type"],
                "type_info": analyze_type_annotation(info["type"]),
                "description": info["description"],
                "required": info["required"],
                "default": info["default"],
                "examples": info["examples"],
            }

        return fields


__all__ = ["Signature", "DynamicSignature"]

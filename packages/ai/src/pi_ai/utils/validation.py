"""
Tool argument validation — mirrors packages/ai/src/utils/validation.ts

Uses jsonschema for full TypeBox/AJV-equivalent validation including:
- Type checking
- Type coercion (via custom validator)
- Required field validation
- Format validation
"""
from __future__ import annotations

import copy
import json
import math
from typing import Any
from urllib.parse import unquote

from ..types import Tool, ToolCall

# Try to import jsonschema
try:
    import jsonschema
    from jsonschema import Draft7Validator
    JSONSCHEMA_AVAILABLE = True
except ImportError:
    JSONSCHEMA_AVAILABLE = False

_MAX_COERCION_DEPTH = 128


def validate_tool_call(tools: list[Tool], tool_call: ToolCall) -> dict[str, Any]:
    """
    Find a tool by name and validate the tool call arguments.
    
    Args:
        tools: Array of tool definitions
        tool_call: The tool call from the LLM
        
    Returns:
        The validated arguments
        
    Raises:
        ValueError: If tool is not found or validation fails
    """
    tool = next((t for t in tools if t.name == tool_call.name), None)
    if not tool:
        raise ValueError(f'Tool "{tool_call.name}" not found')
    return validate_tool_arguments(tool, tool_call)


def _resolve_ref(
    ref: str,
    root_schema: dict[str, Any],
) -> dict[str, Any] | bool | None:
    """Resolve an internal JSON Pointer `$ref` (e.g. `#`, `#/$defs/Foo`) against root_schema."""
    if not isinstance(ref, str):
        return None
    if ref == "#":
        return root_schema
    if not ref.startswith("#/"):
        return None
    target: Any = root_schema
    for raw_part in ref[2:].split("/"):
        part = unquote(raw_part).replace("~1", "/").replace("~0", "~")
        if isinstance(target, dict) and part in target:
            target = target[part]
        elif isinstance(target, list) and part.isdigit():
            idx = int(part)
            if 0 <= idx < len(target):
                target = target[idx]
            else:
                return None
        else:
            return None
    return target if isinstance(target, (dict, bool)) else None


def _schema_allows_string(
    schema: Any,
    root_schema: dict[str, Any],
    _seen_refs: frozenset[str] = frozenset(),
) -> bool:
    """Return True if *schema* accepts a JSON string (conjunctive across keywords)."""
    if isinstance(schema, bool):
        return schema
    if not isinstance(schema, dict):
        return True

    ref = schema.get("$ref")
    if isinstance(ref, str):
        if ref in _seen_refs:
            return False
        resolved = _resolve_ref(ref, root_schema)
        if resolved is not None:
            return _schema_allows_string(resolved, root_schema, _seen_refs | {ref})

    schema_type = schema.get("type")
    if isinstance(schema_type, str):
        if schema_type != "string":
            return False
    elif isinstance(schema_type, list):
        if "string" not in schema_type:
            return False

    if "const" in schema and not isinstance(schema["const"], str):
        return False

    enum_vals = schema.get("enum")
    if isinstance(enum_vals, list) and not any(isinstance(v, str) for v in enum_vals):
        return False

    all_of = schema.get("allOf")
    if isinstance(all_of, list) and all_of:
        if not all(
            _schema_allows_string(branch, root_schema, _seen_refs)
            for branch in all_of
        ):
            return False

    for combiner in ("anyOf", "oneOf"):
        branches = schema.get(combiner)
        if isinstance(branches, list) and branches:
            if not any(
                _schema_allows_string(branch, root_schema, _seen_refs)
                for branch in branches
            ):
                return False

    return True


def _schema_accepts_container(
    schema: Any,
    expected_type: str,
    root_schema: dict[str, Any],
    _seen_refs: frozenset[str] = frozenset(),
) -> bool:
    """Return True if *schema* explicitly or structurally expects ``expected_type`` ('object' or 'array')."""
    if isinstance(schema, bool):
        return schema
    if not isinstance(schema, dict):
        return False

    ref = schema.get("$ref")
    if isinstance(ref, str):
        if ref in _seen_refs:
            return False
        resolved = _resolve_ref(ref, root_schema)
        if resolved is not None:
            return _schema_accepts_container(
                resolved, expected_type, root_schema, _seen_refs | {ref}
            )

    schema_type = schema.get("type")
    if isinstance(schema_type, str):
        if schema_type != expected_type:
            return False
        return True
    if isinstance(schema_type, list):
        if expected_type not in schema_type:
            return False
        return True

    if expected_type == "object" and (
        isinstance(schema.get("properties"), dict)
        or isinstance(schema.get("additionalProperties"), dict)
    ):
        return True
    if expected_type == "array" and "items" in schema:
        return True

    all_of = schema.get("allOf")
    if isinstance(all_of, list) and all_of:
        if any(
            _schema_accepts_container(b, expected_type, root_schema, _seen_refs)
            for b in all_of
        ):
            return True

    for combiner in ("anyOf", "oneOf"):
        branches = schema.get(combiner)
        if isinstance(branches, list) and branches:
            if any(
                _schema_accepts_container(b, expected_type, root_schema, _seen_refs)
                for b in branches
            ):
                return True

    return False


def _schema_accepts_native_scalar(
    schema: Any,
    value: Any,
    root_schema: dict[str, Any],
    _seen_refs: frozenset[str] = frozenset(),
) -> bool:
    """Fallback check (when jsonschema is unavailable) for whether *schema* natively accepts a scalar."""
    if isinstance(schema, bool):
        return schema
    if not isinstance(schema, dict):
        return False

    ref = schema.get("$ref")
    if isinstance(ref, str):
        if ref in _seen_refs:
            return False
        resolved = _resolve_ref(ref, root_schema)
        if resolved is not None:
            return _schema_accepts_native_scalar(resolved, value, root_schema, _seen_refs | {ref})

    raw_type = schema.get("type")
    types = [raw_type] if isinstance(raw_type, str) else ([t for t in raw_type if isinstance(t, str)] if isinstance(raw_type, list) else [])
    if types:
        if isinstance(value, bool):
            return "boolean" in types
        if isinstance(value, int):
            return "integer" in types or "number" in types
        if isinstance(value, float):
            return "number" in types
        if isinstance(value, str):
            return "string" in types
        return False

    for combiner in ("anyOf", "oneOf"):
        branches = schema.get(combiner)
        if isinstance(branches, list) and branches:
            return any(
                _schema_accepts_native_scalar(b, value, root_schema, _seen_refs)
                for b in branches
            )
    return False


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-standard JSON constant not allowed: {token}")


def _parse_json_container(value: str, expected_cls: type[dict] | type[list]) -> Any:
    """Parse a strict RFC 8259 JSON object/array string; return original string on mismatch."""
    raw = value.strip()
    if expected_cls is dict:
        if not (raw.startswith("{") and raw.endswith("}")):
            return value
    elif expected_cls is list:
        if not (raw.startswith("[") and raw.endswith("]")):
            return value
    try:
        parsed = json.loads(raw, parse_constant=_reject_json_constant)
    except (json.JSONDecodeError, ValueError, RecursionError):
        return value
    return parsed if isinstance(parsed, expected_cls) else value


def _is_unconstrained_object_branch(branch: Any) -> bool:
    """Return True for catch-all object schemas like `{"type": "object", "additionalProperties": true}`."""
    if not isinstance(branch, dict):
        return False
    if "$ref" in branch or branch.get("properties") or branch.get("required"):
        return False
    if any(k in branch for k in ("allOf", "anyOf", "oneOf", "patternProperties")):
        return False
    if isinstance(branch.get("additionalProperties"), dict):
        return False
    raw_type = branch.get("type")
    return raw_type == "object" or (isinstance(raw_type, list) and "object" in raw_type)


def _is_valid_under(validator: Any, subschema: Any, value: Any) -> bool:
    try:
        return bool(validator.evolve(schema=subschema).is_valid(value))
    except Exception:
        return False


def _build_validator(root_schema: dict[str, Any]) -> Any:
    if not JSONSCHEMA_AVAILABLE:
        return None
    try:
        return Draft7Validator(root_schema)
    except Exception:
        return None


def _coerce_types(
    instance: Any,
    schema: dict[str, Any],
    root_schema: dict[str, Any] | None = None,
    _seen_refs: frozenset[str] = frozenset(),
    _validator: Any = None,
    _depth: int = 0,
) -> Any:
    """
    Coerce types to match schema, similar to AJV's coerceTypes.

    Supports:
    - JSON-encoded string -> object (dict) or array (list) when schema expects
      object/array and does not accept string
    - string -> number (int/float)
    - number/boolean -> string
    - string -> boolean ("true"/"false")
    - Recursive traversal across `$ref`, `anyOf`, `oneOf`, `allOf`,
      multi-type lists, object `properties`/`additionalProperties`, and `items`/`additionalItems`
    """
    if _depth > _MAX_COERCION_DEPTH or not isinstance(schema, dict):
        return instance

    root = root_schema if root_schema is not None else schema
    validator = _validator if _validator is not None else (_build_validator(root) if root_schema is None else None)

    ref = schema.get("$ref")
    if isinstance(ref, str):
        if ref in _seen_refs:
            return instance
        resolved = _resolve_ref(ref, root)
        if isinstance(resolved, dict):
            return _coerce_types(
                instance, resolved, root, _seen_refs | {ref}, validator, _depth
            )
        return instance

    if instance is None:
        return None

    # Pre-decode JSON-encoded object/array strings when the schema expects a
    # container and does not accept string, so allOf/anyOf/oneOf and outer
    # properties/items all observe the decoded container regardless of order.
    if isinstance(instance, str) and not _schema_allows_string(schema, root, _seen_refs):
        if _schema_accepts_container(schema, "object", root, _seen_refs):
            parsed = _parse_json_container(instance, dict)
            if isinstance(parsed, dict):
                instance = parsed
        if isinstance(instance, str) and _schema_accepts_container(schema, "array", root, _seen_refs):
            parsed = _parse_json_container(instance, list)
            if isinstance(parsed, list):
                instance = parsed

    all_of = schema.get("allOf")
    if isinstance(all_of, list) and all_of:
        for branch in all_of:
            if isinstance(branch, dict):
                instance = _coerce_types(
                    instance, branch, root, _seen_refs, validator, _depth + 1
                )

    for combiner in ("anyOf", "oneOf"):
        branches = schema.get(combiner)
        if not (isinstance(branches, list) and branches):
            continue

        combiner_schema = {combiner: branches}
        if validator is not None:
            if combiner == "oneOf":
                if _is_valid_under(validator, combiner_schema, instance):
                    continue
            else:
                # For anyOf, skip coercion when a specific (non-catch-all) branch
                # already validates `instance`. If only an unconstrained catch-all
                # object branch matches, still try structured branches first.
                specific_branches = [
                    b for b in branches
                    if not _is_unconstrained_object_branch(b)
                ]
                if specific_branches and any(
                    _is_valid_under(validator, b, instance) for b in specific_branches
                ):
                    continue
                if not specific_branches and _is_valid_under(validator, combiner_schema, instance):
                    continue

        if validator is None:
            if isinstance(instance, str) and _schema_allows_string(combiner_schema, root, _seen_refs):
                continue
            if isinstance(instance, (bool, int, float)) and _schema_accepts_native_scalar(
                combiner_schema, instance, root, _seen_refs
            ):
                continue

        matched = False
        first_changed: Any = None
        has_changed = False
        ordered_branches = (
            [b for b in branches if not _is_unconstrained_object_branch(b)]
            + [b for b in branches if _is_unconstrained_object_branch(b)]
            if combiner == "anyOf"
            else branches
        )
        for branch in ordered_branches:
            if not isinstance(branch, dict):
                continue
            coerced = _coerce_types(
                instance, branch, root, _seen_refs, validator, _depth + 1
            )
            if validator is not None:
                valid = (
                    _is_valid_under(validator, branch, coerced)
                    if combiner == "anyOf"
                    else _is_valid_under(validator, combiner_schema, coerced)
                )
                if valid:
                    instance = coerced
                    matched = True
                    break
            if not has_changed and (type(coerced) is not type(instance) or coerced != instance):
                first_changed = coerced
                has_changed = True
        if not matched and has_changed:
            instance = first_changed

    raw_type = schema.get("type")
    if isinstance(raw_type, str):
        types = [raw_type]
    elif isinstance(raw_type, list):
        types = [t for t in raw_type if isinstance(t, str)]
    else:
        types = []

    allows_string = "string" in types

    if "object" in types or (
        not types
        and (
            isinstance(schema.get("properties"), dict)
            or isinstance(schema.get("additionalProperties"), dict)
        )
    ):
        if isinstance(instance, str) and not allows_string and "object" in types:
            instance = _parse_json_container(instance, dict)
        if isinstance(instance, dict):
            properties = schema.get("properties")
            additional = schema.get("additionalProperties")
            result = {}
            for key, value in instance.items():
                if isinstance(properties, dict) and key in properties:
                    result[key] = _coerce_types(
                        value, properties[key], root, frozenset(), validator, _depth + 1
                    )
                elif isinstance(additional, dict):
                    result[key] = _coerce_types(
                        value, additional, root, frozenset(), validator, _depth + 1
                    )
                else:
                    result[key] = value
            return result

    if "array" in types or (not types and "items" in schema):
        if isinstance(instance, str) and not allows_string and "array" in types:
            instance = _parse_json_container(instance, list)
        if isinstance(instance, list):
            items_schema = schema.get("items")
            if isinstance(items_schema, dict):
                return [
                    _coerce_types(item, items_schema, root, frozenset(), validator, _depth + 1)
                    for item in instance
                ]
            if isinstance(items_schema, list):
                additional_items = schema.get("additionalItems")
                coerced_list = []
                for i, item in enumerate(instance):
                    if i < len(items_schema) and isinstance(items_schema[i], dict):
                        coerced_list.append(
                            _coerce_types(
                                item, items_schema[i], root, frozenset(), validator, _depth + 1
                            )
                        )
                    elif i >= len(items_schema) and isinstance(additional_items, dict):
                        coerced_list.append(
                            _coerce_types(
                                item, additional_items, root, frozenset(), validator, _depth + 1
                            )
                        )
                    else:
                        coerced_list.append(item)
                return coerced_list
            return instance

    if ("integer" in types or "number" in types) and isinstance(instance, str) and not allows_string:
        if "_" not in instance:
            if "integer" in types:
                try:
                    return int(instance)
                except (ValueError, TypeError):
                    pass
            if "number" in types:
                try:
                    val = float(instance)
                    if math.isfinite(val):
                        return val
                except (ValueError, TypeError):
                    pass

    if "boolean" in types and isinstance(instance, str) and not allows_string:
        lowered = instance.lower()
        if lowered in ("true", "1", "yes"):
            return True
        if lowered in ("false", "0", "no"):
            return False

    if allows_string and isinstance(instance, (int, float, bool)):
        already_allowed = (
            (isinstance(instance, bool) and "boolean" in types)
            or (
                isinstance(instance, int)
                and not isinstance(instance, bool)
                and ("integer" in types or "number" in types)
            )
            or (isinstance(instance, float) and "number" in types)
        )
        if not already_allowed:
            return str(instance)

    return instance


def validate_tool_arguments(tool: Tool, tool_call: ToolCall) -> dict[str, Any]:
    """
    Validate and coerce tool arguments against the tool's parameter schema.
    
    Mirrors TypeScript validateToolArguments() with AJV:
    - Full JSON Schema validation
    - Type coercion (coerceTypes: true)
    - Formatted error messages
    
    Returns the validated (and potentially coerced) arguments dict.
    Raises ValueError if validation fails.
    """
    args = tool_call.arguments
    schema = tool.parameters

    if not isinstance(args, dict):
        raise ValueError(f"Tool arguments must be an object, got {type(args).__name__}")

    # Clone arguments for coercion (don't mutate original)
    coerced_args = copy.deepcopy(args)

    validator = _build_validator(schema) if JSONSCHEMA_AVAILABLE else None

    # Apply type coercion first (like AJV's coerceTypes)
    coerced_args = _coerce_types(coerced_args, schema, _validator=validator)

    # If jsonschema is not available, fall back to basic validation
    if not JSONSCHEMA_AVAILABLE:
        return _validate_basic(tool, tool_call, coerced_args, schema)

    # Validate with jsonschema
    try:
        if validator is None:
            validator = Draft7Validator(schema)
        validator.validate(coerced_args)
        return coerced_args
    except jsonschema.ValidationError as e:
        # Format error messages similar to AJV
        errors = []
        for error in validator.iter_errors(coerced_args):
            if error.validator == "required" and isinstance(error.instance, dict):
                required = error.validator_value if isinstance(error.validator_value, list) else []
                missing = [field for field in required if field not in error.instance]
                if missing:
                    errors.extend(f"  - {field}: Missing required parameter" for field in missing)
                    continue
            path = ".".join(str(p) for p in error.path) if error.path else "root"
            errors.append(f"  - {path}: {error.message}")
        
        error_text = "\n".join(errors) if errors else f"  - {e.message}"
        error_message = (
            f'Validation failed for tool "{tool.name}":\n'
            f'{error_text}\n\n'
            f'Received arguments:\n'
            f'{_format_json(tool_call.arguments)}'
        )
        raise ValueError(error_message)


def _validate_basic(tool: Tool, tool_call: ToolCall, args: dict[str, Any], schema: dict[str, Any]) -> dict[str, Any]:
    """
    Basic validation fallback when jsonschema is not available.
    Only checks required fields (original behavior).
    """
    resolved_schema: Any = schema
    seen: set[str] = set()
    while isinstance(resolved_schema, dict) and isinstance(resolved_schema.get("$ref"), str):
        ref = resolved_schema["$ref"]
        if ref in seen:
            break
        seen.add(ref)
        target = _resolve_ref(ref, schema)
        if not isinstance(target, dict):
            break
        resolved_schema = target

    required = resolved_schema.get("required", []) if isinstance(resolved_schema, dict) else []
    for field in required:
        if field not in args:
            raise ValueError(
                f'Validation failed for tool "{tool.name}":\n'
                f'  - {field}: Missing required parameter\n\n'
                f'Received arguments:\n'
                f'{_format_json(tool_call.arguments)}'
            )

    return args


def _format_json(obj: Any) -> str:
    """Format JSON with indentation for error messages."""
    return json.dumps(obj, indent=2, ensure_ascii=False)

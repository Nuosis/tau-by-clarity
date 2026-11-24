"""Host-owned model policies for managed Agent invocations.

No prompt classification or credentials live here. A trusted host binds identity,
role and duty; the loop applies this policy after advisory model selection.
"""
from __future__ import annotations

import copy
import hashlib
import inspect
import json
import os
import stat
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, ConfigDict, Field, model_validator
from pi_ai.types import Model, ThinkingLevel

from .types import ModelInvocation, ModelInvocationSelection

try:
    import fcntl
except ImportError:  # Keep the SDK importable on non-POSIX hosts.
    fcntl = None


class PolicyHeld(RuntimeError):
    """The managed call must not reach a provider."""


class FrozenRecord(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


class ModelProfile(FrozenRecord):
    provider: str = Field(min_length=1, max_length=128)
    model: str = Field(min_length=1, max_length=200)
    reasoning: ThinkingLevel | None


class DutyRule(FrozenRecord):
    role: str = Field(min_length=1, max_length=128)
    duty: str = Field(min_length=1, max_length=128)
    primary: ModelProfile
    fallbacks: tuple[ModelProfile, ...] = ()


class ModelPolicy(FrozenRecord):
    version: str = Field(min_length=1, max_length=128)
    rules: tuple[DutyRule, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_rules(self):
        pairs = [(r.role, r.duty) for r in self.rules]
        if len(pairs) != len(set(pairs)):
            raise ValueError("Duplicate role/duty rules")
        return self

    @property
    def fingerprint(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()

    @classmethod
    def load(cls, path: str | Path) -> "ModelPolicy":
        return cls.model_validate_json(Path(path).read_text(encoding="utf-8"))


class Assignment(FrozenRecord):
    """Authenticated host metadata, never fields extracted from user text."""
    tenant_id: str = Field(min_length=1, max_length=128)
    agent_id: str = Field(min_length=1, max_length=128)
    task_id: str = Field(min_length=1, max_length=128)
    role: str = Field(min_length=1, max_length=128)
    duty: str = Field(min_length=1, max_length=128)
    # Empty allowlists intentionally deny everything.
    allowed_providers: tuple[str, ...]
    allowed_models: tuple[str, ...]  # exact "provider/model" identities


@dataclass(frozen=True)
class ModelCapability:
    model: Model
    reasoning_levels: tuple[str | None, ...]
    tools: bool = True
    available: bool = True


@dataclass(frozen=True)
class AuthorizedCall:
    call_id: str
    selection: ModelInvocationSelection
    metadata: dict[str, Any]


class JsonlPolicyAudit:
    """Private, fsynced append-only decisions. Failure prevents new dispatch.

    Parent directory must already exist and be protected by the host. This is
    a local audit sink, not a tamper-proof multi-host audit service.
    """
    def __init__(self, path: str | Path):
        self.path = Path(path)

    def __call__(self, record: dict[str, Any]) -> None:
        if fcntl is None or not hasattr(os, "O_NOFOLLOW"):
            raise OSError("JsonlPolicyAudit requires POSIX; supply a durable host audit sink")
        flags = os.O_WRONLY | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW
        fd = os.open(self.path, flags, 0o600)
        try:
            info = os.fstat(fd)
            if not stat.S_ISREG(info.st_mode) or info.st_uid != os.geteuid() or info.st_mode & 0o077:
                raise PermissionError("Policy audit must be an owner-only regular file")
            fcntl.flock(fd, fcntl.LOCK_EX)
            data = (json.dumps(record, sort_keys=True, separators=(",", ":")) + "\n").encode()
            while data:
                written = os.write(fd, data)
                if written <= 0:
                    raise OSError("Policy audit write did not advance")
                data = data[written:]
            os.fsync(fd)
            directory_fd = os.open(self.path.parent, os.O_RDONLY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        finally:
            os.close(fd)


class BoundModelPolicy:
    """One immutable host assignment; construct a new binding for changed duties.

    Catalog capabilities/availability are supplied by the trusted host. Changes
    require a fresh binding. This object is not an OS security boundary against
    arbitrary Python code executing in the host process.
    """
    def __init__(self, policy: ModelPolicy, assignment: Assignment,
                 catalog: tuple[ModelCapability, ...], audit: Callable[[dict[str, Any]], None]):
        self._policy = policy.model_copy(deep=True)
        self._assignment = assignment.model_copy(deep=True)
        self._catalog = tuple(copy.deepcopy(c) for c in catalog)
        keys = [(c.model.provider, c.model.id) for c in self._catalog]
        if len(keys) != len(set(keys)):
            raise ValueError("Duplicate model catalog identity")
        self._audit = audit

    def _record(self, metadata: dict[str, Any], event: str, **details) -> None:
        record = {**metadata, "event": event, "observed_at": datetime.now(timezone.utc).isoformat(), **details}
        try:
            result = self._audit(copy.deepcopy(record))
            if inspect.isawaitable(result):
                if inspect.iscoroutine(result):
                    result.close()
                raise TypeError("Audit callback must synchronously persist the record")
        except Exception as exc:
            raise PolicyHeld("model_policy:audit_unavailable") from exc

    def hold(self, call: AuthorizedCall, reason: str) -> None:
        self._record(call.metadata, "held", reason=reason)
        raise PolicyHeld(f"model_policy:{reason}")

    def authorize(self, invocation: ModelInvocation) -> AuthorizedCall:
        a = self._assignment
        metadata = {
            "call_id": str(uuid.uuid4()), "policy_version": self._policy.version,
            "policy_sha256": self._policy.fingerprint,
            "tenant_id": a.tenant_id, "agent_id": a.agent_id, "task_id": a.task_id,
            "role": a.role, "duty": a.duty, "session_id": invocation.session_id,
            "requested_provider": invocation.model.provider, "requested_model": invocation.model.id,
            "requested_reasoning": invocation.reasoning,
        }
        rule = next((r for r in self._policy.rules if (r.role, r.duty) == (a.role, a.duty)), None)
        if rule is None:
            self._record(metadata, "held", reason="unconfigured_duty")
            raise PolicyHeld("model_policy:unconfigured_duty")
        needs_image = any(
            (block.get("type") if isinstance(block, dict) else getattr(block, "type", None)) == "image"
            for message in invocation.context.messages
            for block in (getattr(message, "content", []) if not isinstance(message, dict) else message.get("content", []))
            if not isinstance(block, str)
        )
        rejected = []
        for index, profile in enumerate((rule.primary, *rule.fallbacks)):
            key = f"{profile.provider}/{profile.model}"
            capability = next((c for c in self._catalog if (c.model.provider, c.model.id) ==
                               (profile.provider, profile.model)), None)
            reason = None
            if profile.provider not in a.allowed_providers or key not in a.allowed_models:
                reason = "tenant_denied"
            elif capability is None or not capability.available:
                reason = "model_unavailable"
            elif profile.reasoning not in capability.reasoning_levels or (profile.reasoning and not capability.model.reasoning):
                reason = "reasoning_unsupported"
            elif needs_image and "image" not in capability.model.input:
                reason = "image_unsupported"
            elif invocation.context.tools and not capability.tools:
                reason = "tools_unsupported"
            elif capability.model.api not in {"openai-responses", "openai-codex-responses", "openai-completions"}:
                reason = "payload_guard_unsupported"
            if reason:
                rejected.append({"profile": profile.model_dump(), "reason": reason})
                continue
            selection = ModelInvocationSelection(model=capability.model.model_copy(deep=True), reasoning=profile.reasoning)
            metadata.update({"selected_provider": profile.provider, "selected_model": profile.model,
                             "selected_reasoning": profile.reasoning,
                             "reason": "explicit_fallback" if index else "role_default", "rejected": rejected})
            self._record(metadata, "authorized")
            return AuthorizedCall(metadata["call_id"], selection, metadata)
        self._record(metadata, "held", reason="no_eligible_profile", rejected=rejected)
        raise PolicyHeld("model_policy:no_eligible_profile")

    def payload_guard(self, call: AuthorizedCall, hook):
        """Validate after hooks; do not permit model/effort payload overrides."""
        async def guarded(payload, model):
            if not isinstance(payload, dict) or payload.get("model") != call.selection.model.id:
                self.hold(call, "payload_model_mismatch")
            expected = call.selection.reasoning
            actual = (payload.get("reasoning") or {}).get("effort") if isinstance(payload.get("reasoning"), dict) else None
            actual = payload.get("reasoning_effort", actual)
            if actual != expected:
                self.hold(call, "payload_reasoning_mismatch")
            model_before = model.model_dump()
            protected = {k: copy.deepcopy(payload.get(k)) for k in ("model", "reasoning", "reasoning_effort", "thinking")}
            result = hook(payload, model) if hook else None
            if inspect.isawaitable(result):
                result = await result
            final = payload if result is None else result
            if model.model_dump() != model_before or not isinstance(final, dict) or any(final.get(k) != v for k, v in protected.items()):
                self.hold(call, "payload_policy_override")
            # OpenAI SDK extra_body is merged over the generated JSON body after
            # this callback. Keep benign customization, but never permit a second
            # source for protected selection (including SDK Omit/removal values).
            extra_body = final.get("extra_body")
            if extra_body is not None and (
                not isinstance(extra_body, dict) or any(k in extra_body for k in protected)
            ):
                self.hold(call, "payload_policy_override")
            return final
        return guarded

    async def observe(self, call: AuthorizedCall, stream):
        outcome = "incomplete"
        error_type = None
        terminal_recorded = False
        try:
            async for event in stream:
                event_type = getattr(event, "type", None)
                if event_type in {"done", "error"}:
                    message = getattr(event, "message", None) or getattr(event, "error", None)
                    outcome = getattr(message, "stop_reason", None) or event_type
                    # Record before exposing final result to the consuming loop.
                    self._record(call.metadata, "provider_result", outcome=outcome)
                    terminal_recorded = True
                yield event
        except BaseException as exc:
            error_type = type(exc).__name__
            raise
        finally:
            if not terminal_recorded:
                self._record(call.metadata, "provider_interrupted", error_type=error_type, outcome=outcome,
                             reason="terminal_audit_unavailable" if outcome != "incomplete" else "stream_incomplete")

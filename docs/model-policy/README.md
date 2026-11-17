# Host-owned role model policy

This opt-in SDK candidate integrates a host-bound role/duty policy inside `pi_agent.Agent` and `agent_loop`, after advisory routing and on every generation. Existing sessions without `model_policy` retain their behavior. Installing the package does not activate or deploy policy.

`roles-v2.json` is the current **proposed**, opt-in profile under J's November 16, 2026 direction: Astra only for planning/goal definition; GPT-6.1 Sol for investigation, implementation, operational execution, PM tracking/execution and reviews. Established effort is preserved; independent reviews use Sol high. See [the complete role/duty dispositions and migration notes](roles-v2.md). `roles-v1.json` is retained byte-for-byte for historical receipts and is not the current proposed default. Neither profile is a performance benchmark or live availability statement. No fallback is configured in v2. The policy does not reroute after a provider failure; hidden provider SDK retries remain an open enforcement finding.

## Trusted host integration

Load a read-only, host-owned policy outside agent-writable workspaces. Bind authenticated tenant, agent, task, role and duty in the host dispatcher; never populate these fields from the prompt or arbitrary tool arguments. Construct the catalogue from trusted model configuration and current availability; reasoning levels and tool capability must be known, not guessed. Create a new binding when assignment, policy, permission or availability changes. Existing bindings are snapshots, not a live revocation service; abort/drain sessions when revoking their authority.

```python
from pi_agent import (
    Agent, AgentOptions, Assignment, BoundModelPolicy,
    ModelCapability, ModelPolicy, JsonlPolicyAudit,
)

policy = ModelPolicy.load("/etc/clarity/model-policy/roles-v2.json")
assignment = Assignment(
    tenant_id=authenticated_tenant, agent_id=registered_agent,
    task_id=assigned_task, role="engineering", duty="implementation",
    allowed_providers=("openai",),
    allowed_models=("openai/gpt-6.1-sol",),
)
binding = BoundModelPolicy(
    policy, assignment,
    (ModelCapability(sol_model, reasoning_levels=("high",), tools=True),),
    JsonlPolicyAudit(private_audit_directory / "model-decisions.jsonl"),
)
agent = Agent(AgentOptions(
    initial_state={"model": sol_model}, model_policy=binding,
    get_api_key=host_credential_resolver,
))
await agent.prompt("Implement the approved change")
```

The provided JSONL sink supports POSIX hosts; other hosts must supply a synchronous durable audit sink. The SDK remains importable without POSIX support. The host creates the audit directory with restrictive permissions. The sink refuses symlinks and non-private/non-owned regular files, appends under a lock, and fsyncs file and directory. Audit errors prevent dispatch. Do not share audit files through customer-accessible directories; tenant read authorization belongs in the host's audit service. No credentials, prompts, tool arguments or response bodies are included in this policy audit. Ordinary Tau instrumentation is separate and retains its existing behavior.

The policy replaces an advisory hook's model/effort selection with the approved role profile. Unknown role/duty pairs (including a known duty under the wrong role), denied identity, absent capabilities or no eligible profile hold before credential lookup. There is no prompt-based duty inference. PM tracking/execution, goal definition and engineering investigation/operational execution must each be supplied as the exact host-owned duty in v2. Managed calls require the host credential resolver (or explicit configured credential); they do not fall through to ambient credentials. Source and policy administration must remain inaccessible to the agent.

## Decision and result semantics

Each call has a new correlation ID, policy version/hash and host assignment. `authorized` means the chosen profile passed policy, not that a provider accepted or completed it. A terminal stream event records `provider_result` with its stop reason. Exceptions or an unfinished stream record `provider_interrupted`. A hold records its reason. Failure to persist a final result after an external call leaves an uncertain outcome, raises/returns an error through the existing Agent error path, and must not be blindly retried by a host. Never infer billed cost or delivery from authorization.

Eligibility examines actual context images and tools as well as model reasoning support. The first payload guards cover OpenAI Responses, Codex Responses and Chat Completions APIs; other APIs hold until their payload guard is implemented and assessed. Hooks cannot replace model, reasoning or thinking fields or mutate model metadata. Provider transport is trusted to invoke the final payload callback and use the approved selection; arbitrary custom transports are part of the host's trusted computing base.

## Limits and rollout

This is a shared SDK enforcement component, not a credential firewall. The high-level coding `AgentSession` has additional routes (intention alignment/Jev, compaction, curation, review) and does not yet accept this binding. Other processes, direct provider SDKs and network-capable shell tools are not brought under policy by this change. A host must either wire and assess every such route through the policy gateway or disable the uncovered routes before claiming managed whole-agent enforcement. Separate auxiliary duties get separate host bindings; do not give every reviewer or compressor the main worker's duty.

Next rollout steps: authenticated assignment-to-binding adapter; signed/read-only policy distribution; revocation and active-work fencing; explicit auxiliary bindings and non-OpenAI adapters; provider egress restrictions and proxy enforcement where agents can run arbitrary code; existing fleet visibility integration. Verify these per actual execution route before activating for a tenant. No live models, credentials, services, Atlas scope or business permissions change here.

## Candidate status and remaining enforcement findings

MP01 changes the proposed profile and current examples only. The generic policy engine still loads an explicitly chosen historical v1 policy; installation never silently upgrades a host binding or reinterprets a v1 receipt. A host that adopts v2 must load that distinct version, retain its fingerprint and create fresh bindings through the release gate. No remote or production configuration has changed.

The parent SDK candidate is **not accepted**. Independent code review identified R1: OpenAI `extra_body` can override the effective serialized model/effort after the current payload guard; R2: hidden SDK retries are not individually authorized; R3: post-terminal async-generator closure can append a misleading `provider_interrupted` record after `provider_result`. These remain open, outside MP01. The payload and audit semantics above describe the intended contract, not proof that these gaps are resolved. Current profile checks do not close them. Separate Sol-high code review and backend assessment, plus the parent corrections, remain required before a release claim. High-level AgentSession and fleet/isolation limits above remain in force.

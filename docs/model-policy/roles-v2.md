# Proposed clarity-roles-v2 dispositions

Status: local proposed configuration, not activated. This additive profile implements J's November 16, 2026 Codex model direction. Provider is `openai` throughout; every fallback list is empty. There is no catch-all rule.

| Trusted role | Trusted duty | Exact model | Reasoning | Change from v1 |
| --- | --- | --- | --- | --- |
| project_manager | planning | gpt-6-astra | medium | Unchanged |
| project_manager | goal_definition | gpt-6-astra | medium | New explicit planning duty; PM effort retained |
| project_manager | tracking | gpt-6.1-sol | medium | New explicit non-planning duty; PM effort retained |
| project_manager | execution | gpt-6.1-sol | medium | New explicit non-planning duty; PM effort retained |
| coordinator | complex_coordination | gpt-6.1-sol | medium | Model changed from Astra; effort retained |
| engineering | investigation | gpt-6.1-sol | high | New explicit duty; engineering effort retained |
| engineering | implementation | gpt-6.1-sol | high | Unchanged |
| engineering | operational_execution | gpt-6.1-sol | high | New explicit duty; engineering effort retained |
| code_reviewer | code_review | gpt-6.1-sol | high | Unchanged independent review |
| ui_reviewer | functional_assessment | gpt-6.1-sol | high | Unchanged independent review |
| security | diagnosis | gpt-6.1-sol | medium | Model changed from Astra; effort retained |
| security | implementation | gpt-6.1-sol | high | Unchanged |
| security | verification | gpt-6.1-sol | high | Unchanged |

These thirteen pairs are the entire v2 supported set. All eight v1 pairs remain covered. `complex_coordination` includes coordination tracking/execution and is never an implicit planning alias. The host must assign `project_manager/planning` or `project_manager/goal_definition` for those planning duties. Role/duty authority must come from authenticated host assignment, never prompt wording or arbitrary tool arguments. A known duty under another role, an unknown role, or an unknown duty holds as `unconfigured_duty` before credentials/provider dispatch. Do not add a generic fallback, infer a duty or relabel execution as planning to obtain Astra. Tenant restrictions may narrow these exact profiles; unavailable or denied Sol cannot fall back to Astra.

The profile records exact model/effort choices; a model's live availability/capability is still supplied by trusted host metadata. A provider, permission or capability mismatch holds under the existing policy engine. The new duty efforts inherit the existing role's effort; this update does not lower review effort. Independent backend assessment remains a separate Sol-high session. MP01 adds no backend host adapter or uncovered auxiliary duty mapping.

## Migration and evidence history

Load `roles-v2.json` explicitly for a proposed new binding. `version` is `clarity-roles-v2`, so its policy fingerprint and new authorization receipts differ from v1. Copy a reviewed version to a protected host-owned location only through the release gate. Existing bindings are snapshots: creating or installing v2 never upgrades a running binding, changes a tenant runtime or grants new permissions. Revocation/abort/drain remains a host responsibility.

Keep `roles-v1.json` unchanged, including its historical Astra coordination/diagnosis mappings. It is a historical starting profile, not the current proposed configuration. Never modify old audit receipts or old assessment results to make them look like v2 outcomes. New assessment expectations must name v2 and retain the input/build/output hashes. The generic engine intentionally accepts an explicitly loaded historical policy; v2 is a host-selected profile, not a global policy-version migration mechanism.

## Current assessment expectations

Positively exercise all thirteen pairs with exact model and effort readback. Also exercise unknown role/duty, wrong role for a known duty, planning-like prompts under execution, valid-duty prompt text under an unknown duty, opposite advisory model choice, denied Sol and unavailable Sol. Expect exact selections or HOLD, never silent downgrade. Model-policy version/hash and raw private audit should agree with the chosen profile. Local authorization checks alone do not establish Agent or serialized HTTP enforcement.

The parent candidate remains unaccepted: R1 effective `extra_body` model/effort overrides, R2 hidden SDK retries and R3 post-terminal `GeneratorExit` audit semantics are OPEN. MP01 does not modify their Python implementation. Preserve parent enforcement/isolation criteria, including every generation and retry, effective payload integrity, eventual audit correctness, tenant separation and credential/egress boundaries. Separate independent code review and backend assessment are still required. AgentSession auxiliary calls, direct SDK/tools, fleet coverage, production behavior, live provider quality and cost/latency remain unproven. No deployment, remote model/configuration or credential changes are authorized by this profile file.

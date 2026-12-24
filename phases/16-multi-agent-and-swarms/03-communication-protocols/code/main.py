"""
Multi-agent communication protocols demo (A2A, ACP, ANP).

Docs: phases/16-multi-agent-and-swarms/03-communication-protocols/docs/en.md
Ported to Python stdlib from the original TypeScript demo. Uses HMAC-SHA256
from stdlib as a self-contained substitute for Ed25519 signing/verification.
"""

from __future__ import annotations

import asyncio
import base64
import copy
import hashlib
import hmac
import secrets
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable, Literal


MessageRole = Literal["user", "agent"]
TaskState = Literal[
    "submitted",
    "working",
    "input-required",
    "auth-required",
    "completed",
    "failed",
    "canceled",
    "rejected",
]
TERMINAL_STATES: set[TaskState] = {"completed", "failed", "canceled", "rejected"}


@dataclass
class TrajectoryEntry:
    reasoning: str
    timestamp: float
    tool_name: str | None = None
    tool_input: Any = None
    tool_output: Any = None


@dataclass
class AgentMessage:
    id: str
    role: MessageRole
    parts: list[dict[str, Any]]
    timestamp: float
    trajectory: list[TrajectoryEntry] | None = None
    reply_to: str | None = None


def create_message(
    role: MessageRole,
    parts: list[dict[str, Any]],
    reply_to: str | None = None,
) -> AgentMessage:
    return AgentMessage(
        id=str(uuid.uuid4()),
        role=role,
        parts=parts,
        reply_to=reply_to,
        timestamp=time.time(),
    )


def text_message(role: MessageRole, text: str) -> AgentMessage:
    return create_message(role, [{"kind": "text", "text": text}])


@dataclass
class Skill:
    id: str
    name: str
    description: str
    tags: list[str]
    input_modes: list[str]
    output_modes: list[str]


@dataclass
class AgentCard:
    name: str
    description: str
    version: str
    url: str
    capabilities: dict[str, bool]
    default_input_modes: list[str]
    default_output_modes: list[str]
    skills: list[Skill]


class AgentRegistry:
    def __init__(self) -> None:
        self._cards: dict[str, AgentCard] = {}

    def register(self, card: AgentCard) -> None:
        self._cards[card.name] = card

    def discover_by_skill_tag(self, tag: str) -> list[AgentCard]:
        return [
            card
            for card in self._cards.values()
            if any(tag in skill.tags for skill in card.skills)
        ]

    def discover_by_input_mode(self, mime_type: str) -> list[AgentCard]:
        return [
            card
            for card in self._cards.values()
            if mime_type in card.default_input_modes
            or any(mime_type in skill.input_modes for skill in card.skills)
        ]

    def resolve(self, name: str) -> AgentCard | None:
        return self._cards.get(name)

    def list_all(self) -> list[AgentCard]:
        return list(self._cards.values())


@dataclass
class TaskStatus:
    state: TaskState
    timestamp: float
    message: AgentMessage | None = None


@dataclass
class Artifact:
    id: str
    name: str
    parts: list[dict[str, Any]]


@dataclass
class Task:
    id: str
    context_id: str
    status: TaskStatus
    artifacts: list[Artifact] = field(default_factory=list)
    history: list[AgentMessage] = field(default_factory=list)


TaskHandler = Callable[[Task, AgentMessage], AsyncIterator[dict[str, Any]]]


class TaskManager:
    def __init__(self) -> None:
        self._tasks: dict[str, Task] = {}
        self._handlers: dict[str, TaskHandler] = {}
        self._listeners: dict[str, list[Callable[[dict[str, Any]], None]]] = {}

    def register_handler(self, agent_name: str, handler: TaskHandler) -> None:
        self._handlers[agent_name] = handler

    def subscribe(self, task_id: str, listener: Callable[[dict[str, Any]], None]) -> None:
        self._listeners.setdefault(task_id, []).append(listener)

    async def send_message(
        self,
        agent_name: str,
        message: AgentMessage,
        context_id: str | None = None,
    ) -> Task:
        handler = self._handlers.get(agent_name)
        if handler is None:
            task = self._create_task(context_id)
            task.status = TaskStatus(
                state="rejected",
                timestamp=time.time(),
                message=text_message("agent", f"No handler for {agent_name}"),
            )
            return task

        task = self._create_task(context_id)
        task.history.append(message)
        task.status = TaskStatus(state="submitted", timestamp=time.time())
        await self._process_task(task, handler, message)
        return task

    def get_task(self, task_id: str) -> Task | None:
        return self._tasks.get(task_id)

    def cancel_task(self, task_id: str) -> bool:
        task = self._tasks.get(task_id)
        if task is None or task.status.state in TERMINAL_STATES:
            return False
        task.status = TaskStatus(state="canceled", timestamp=time.time())
        self._emit(task_id, {"kind": "statusUpdate", "taskId": task_id, "status": task.status})
        return True

    def _create_task(self, context_id: str | None = None) -> Task:
        task = Task(
            id=str(uuid.uuid4()),
            context_id=context_id or str(uuid.uuid4()),
            status=TaskStatus(state="submitted", timestamp=time.time()),
        )
        self._tasks[task.id] = task
        return task

    async def _process_task(
        self,
        task: Task,
        handler: TaskHandler,
        message: AgentMessage,
    ) -> None:
        task.status = TaskStatus(state="working", timestamp=time.time())
        self._emit(task.id, {"kind": "statusUpdate", "taskId": task.id, "status": task.status})

        try:
            async for event in handler(task, message):
                if task.status.state in TERMINAL_STATES:
                    break
                if event["kind"] == "statusUpdate":
                    task.status = event["status"]
                elif event["kind"] == "artifactUpdate":
                    artifact: Artifact = event["artifact"]
                    existing = next((a for a in task.artifacts if a.id == artifact.id), None)
                    if existing and event.get("append"):
                        existing.parts.extend(artifact.parts)
                    else:
                        task.artifacts.append(artifact)
                self._emit(task.id, event)
        except Exception as exc:
            task.status = TaskStatus(
                state="failed",
                timestamp=time.time(),
                message=text_message("agent", str(exc)),
            )
            self._emit(
                task.id,
                {"kind": "statusUpdate", "taskId": task.id, "status": task.status},
            )

    def _emit(self, task_id: str, event: dict[str, Any]) -> None:
        for listener in self._listeners.get(task_id, []):
            listener(event)


@dataclass
class AuditEntry:
    run_id: str
    agent_name: str
    input: list[AgentMessage]
    output: list[AgentMessage]
    trajectory: list[TrajectoryEntry]
    status: Literal["created", "in-progress", "completed", "failed", "awaiting"]
    started_at: float
    completed_at: float | None = None
    session_id: str | None = None


class AuditableRunner:
    def __init__(self) -> None:
        self._log: list[AuditEntry] = []
        self._handlers: dict[
            str,
            Callable[[list[AgentMessage]], Any],
        ] = {}

    def register_agent(self, name: str, handler: Callable[[list[AgentMessage]], Any]) -> None:
        self._handlers[name] = handler

    async def run(
        self,
        agent_name: str,
        input_messages: list[AgentMessage],
        session_id: str | None = None,
    ) -> AuditEntry:
        entry = AuditEntry(
            run_id=str(uuid.uuid4()),
            agent_name=agent_name,
            input=copy.deepcopy(input_messages),
            output=[],
            trajectory=[],
            status="created",
            started_at=time.time(),
            session_id=session_id,
        )
        self._log.append(entry)

        handler = self._handlers.get(agent_name)
        if handler is None:
            entry.status = "failed"
            return entry

        entry.status = "in-progress"
        try:
            result = await handler(input_messages)
            entry.output = copy.deepcopy(result["output"])
            entry.trajectory = copy.deepcopy(result["trajectory"])
            entry.status = "completed"
            entry.completed_at = time.time()
        except Exception as exc:
            entry.status = "failed"
            entry.trajectory.append(
                TrajectoryEntry(reasoning=f"Error: {exc}", timestamp=time.time())
            )
            entry.completed_at = time.time()
        return entry

    def get_full_audit_log(self) -> list[AuditEntry]:
        return copy.deepcopy(self._log)

    def get_audit_log_for_agent(self, agent_name: str) -> list[AuditEntry]:
        return copy.deepcopy([e for e in self._log if e.agent_name == agent_name])

    def get_audit_log_for_session(self, session_id: str) -> list[AuditEntry]:
        return copy.deepcopy([e for e in self._log if e.session_id == session_id])

    def get_trajectory_for_run(self, run_id: str) -> list[TrajectoryEntry]:
        entry = next((e for e in self._log if e.run_id == run_id), None)
        return copy.deepcopy(entry.trajectory) if entry else []


@dataclass
class VerificationMethod:
    id: str
    type: str
    controller: str
    public_key_b64: str


@dataclass
class DIDDocument:
    id: str
    verification_method: list[VerificationMethod]
    authentication: list[str]
    key_agreement: list[str]
    human_authorization: list[str]
    service: list[dict[str, str]]


@dataclass
class AgentIdentity:
    did: str
    document: DIDDocument
    secret_key: bytes


class IdentityRegistry:
    """In-memory DID document registry (uses HMAC-SHA256 for stdlib portability)."""

    def __init__(self) -> None:
        self._documents: dict[str, DIDDocument] = {}

    def publish(self, doc: DIDDocument) -> None:
        self._documents[doc.id] = doc

    def resolve(self, did: str) -> DIDDocument | None:
        return self._documents.get(did)

    def verify(self, did: str, signature: str, payload: str) -> bool:
        doc = self._documents.get(did)
        if doc is None:
            return False
        auth_keys = [
            vm for vm in doc.verification_method if vm.id in doc.authentication
        ]
        for key in auth_keys:
            raw_key = base64.b64decode(key.public_key_b64.encode("ascii"))
            expected = hmac.new(
                raw_key, payload.encode("utf-8"), hashlib.sha256
            ).hexdigest()
            if hmac.compare_digest(expected, signature):
                return True
        return False

    def requires_human_auth(self, did: str, operation_key_id: str) -> bool:
        doc = self._documents.get(did)
        return bool(doc and operation_key_id in doc.human_authorization)


def create_identity(domain: str, agent_name: str) -> AgentIdentity:
    did = f"did:wba:{domain}:agent:{agent_name}"
    secret_key = secrets.token_bytes(32)
    key_b64 = base64.b64encode(secret_key).decode("ascii")
    key_id = f"{did}#key-1"
    enc_key_id = f"{did}#key-x25519-1"

    document = DIDDocument(
        id=did,
        verification_method=[
            VerificationMethod(
                id=key_id,
                type="HmacSha256DemoKey2026",
                controller=did,
                public_key_b64=key_b64,
            ),
            VerificationMethod(
                id=enc_key_id,
                type="X25519KeyAgreementKey2019",
                controller=did,
                public_key_b64=key_b64,
            ),
        ],
        authentication=[key_id],
        key_agreement=[enc_key_id],
        human_authorization=[],
        service=[
            {
                "id": f"{did}#agent-description",
                "type": "AgentDescription",
                "serviceEndpoint": f"https://{domain}/agents/{agent_name}/ad.json",
            }
        ],
    )
    return AgentIdentity(did=did, document=document, secret_key=secret_key)


def sign_payload(identity: AgentIdentity, payload: str) -> str:
    return hmac.new(
        identity.secret_key, payload.encode("utf-8"), hashlib.sha256
    ).hexdigest()


class ProtocolGateway:
    def __init__(
        self,
        registry: AgentRegistry,
        task_manager: TaskManager,
        audit_runner: AuditableRunner,
        identity_registry: IdentityRegistry,
    ) -> None:
        self._registry = registry
        self._task_manager = task_manager
        self._audit_runner = audit_runner
        self._identity_registry = identity_registry

    async def delegate_task(
        self,
        from_did: str,
        signature: str,
        target_agent: str,
        message: AgentMessage,
        session_id: str | None = None,
    ) -> dict[str, Any]:
        if not self._identity_registry.verify(from_did, signature, message.id):
            return {"error": "Identity verification failed"}

        card = self._registry.resolve(target_agent)
        if card is None:
            return {"error": f"Agent {target_agent} not found in registry"}

        audit = await self._audit_runner.run(target_agent, [message], session_id)
        task = await self._task_manager.send_message(target_agent, message)
        return {"task": task, "audit": audit}

    async def discover_and_delegate(
        self,
        from_did: str,
        signature: str,
        skill_tag: str,
        message: AgentMessage,
    ) -> dict[str, Any]:
        candidates = self._registry.discover_by_skill_tag(skill_tag)
        if not candidates:
            return {"error": f"No agents found with skill tag: {skill_tag}"}
        return await self.delegate_task(
            from_did, signature, candidates[0].name, message
        )


async def protocol_demo() -> None:
    registry = AgentRegistry()
    registry.register(
        AgentCard(
            name="researcher",
            description="Searches and summarizes findings",
            version="1.0.0",
            url="https://researcher.local/a2a/v1",
            capabilities={"streaming": True, "pushNotifications": False},
            default_input_modes=["text/plain"],
            default_output_modes=["text/plain", "application/json"],
            skills=[
                Skill(
                    id="web-research",
                    name="Web Research",
                    description="Searches the web",
                    tags=["research", "search", "summarization"],
                    input_modes=["text/plain"],
                    output_modes=["application/json"],
                )
            ],
        )
    )
    registry.register(
        AgentCard(
            name="coder",
            description="Writes code from specs",
            version="1.0.0",
            url="https://coder.local/a2a/v1",
            capabilities={"streaming": False, "pushNotifications": False},
            default_input_modes=["text/plain", "application/json"],
            default_output_modes=["text/plain"],
            skills=[
                Skill(
                    id="code-gen",
                    name="Code Generation",
                    description="Generates code",
                    tags=["coding", "generation"],
                    input_modes=["text/plain", "application/json"],
                    output_modes=["text/plain"],
                )
            ],
        )
    )

    task_manager = TaskManager()
    audit_runner = AuditableRunner()
    research_trajectory: list[TrajectoryEntry] = []

    async def researcher_handler(
        task: Task, message: AgentMessage
    ) -> AsyncIterator[dict[str, Any]]:
        yield {
            "kind": "statusUpdate",
            "taskId": task.id,
            "status": TaskStatus(state="working", timestamp=time.time()),
        }

        research_trajectory.append(
            TrajectoryEntry(
                reasoning="Searching for React 19 documentation",
                tool_name="web_search",
                tool_input={"query": "React 19 compiler features"},
                tool_output={
                    "results": ["react.dev/blog/react-19", "github.com/react/react"]
                },
                timestamp=time.time(),
            )
        )
        research_trajectory.append(
            TrajectoryEntry(
                reasoning="Extracting key findings from search results",
                tool_name="doc_analysis",
                tool_input={"url": "react.dev/blog/react-19"},
                tool_output={
                    "summary": "React 19 compiler auto-memoizes, no manual useMemo needed"
                },
                timestamp=time.time(),
            )
        )

        yield {
            "kind": "artifactUpdate",
            "taskId": task.id,
            "artifact": Artifact(
                id=str(uuid.uuid4()),
                name="research-results",
                parts=[
                    {
                        "kind": "data",
                        "data": {
                            "findings": [
                                "React 19 compiler auto-memoizes components",
                                "No more manual useMemo/useCallback needed",
                                "Compiler runs at build time, not runtime",
                            ],
                            "sources": ["react.dev/blog/react-19"],
                        },
                        "mediaType": "application/json",
                    }
                ],
            ),
            "append": False,
            "lastChunk": True,
        }
        yield {
            "kind": "statusUpdate",
            "taskId": task.id,
            "status": TaskStatus(state="completed", timestamp=time.time()),
        }

    task_manager.register_handler("researcher", researcher_handler)

    async def researcher_audit_handler(_msgs: list[AgentMessage]) -> dict[str, Any]:
        return {
            "output": [text_message("agent", "React 19 compiler auto-memoizes components")],
            "trajectory": research_trajectory,
        }

    audit_runner.register_agent("researcher", researcher_audit_handler)

    identity_registry = IdentityRegistry()
    coder_identity = create_identity("coder.local", "coder")
    researcher_identity = create_identity("researcher.local", "researcher")
    identity_registry.publish(coder_identity.document)
    identity_registry.publish(researcher_identity.document)

    gateway = ProtocolGateway(
        registry, task_manager, audit_runner, identity_registry
    )

    print("=== Protocol Demo ===\n")

    print("1. Agent Discovery (A2A)")
    research_agents = registry.discover_by_skill_tag("research")
    print(
        f"   Found {len(research_agents)} agent(s):",
        [a.name for a in research_agents],
    )

    print("\n2. Identity Verification (ANP)")
    message = text_message("user", "Research React 19 compiler features")
    signature = sign_payload(coder_identity, message.id)
    verified = identity_registry.verify(coder_identity.did, signature, message.id)
    print(f"   Coder DID: {coder_identity.did}")
    print(f"   Signature verified: {verified}")

    print("\n3. Task Delegation (A2A + ACP + ANP)")
    result = await gateway.delegate_task(
        coder_identity.did, signature, "researcher", message, "session-001"
    )
    if "error" in result:
        print(f"   Error: {result['error']}")
        return

    task: Task = result["task"]
    audit: AuditEntry = result["audit"]
    print(f"   Task ID: {task.id}")
    print(f"   Task state: {task.status.state}")
    print(f"   Artifacts: {len(task.artifacts)}")

    print("\n4. Audit Trail (ACP)")
    print(f"   Run ID: {audit.run_id}")
    print(f"   Status: {audit.status}")
    print(f"   Trajectory steps: {len(audit.trajectory)}")
    for step in audit.trajectory:
        print(f"     - {step.reasoning}")
        if step.tool_name:
            print(f"       Tool: {step.tool_name}")

    print("\n5. Full Audit Log")
    full_log = audit_runner.get_full_audit_log()
    print(f"   Total runs: {len(full_log)}")
    for entry in full_log:
        duration = (
            f"{(entry.completed_at - entry.started_at) * 1000:.1f}ms"
            if entry.completed_at is not None
            else "in-progress"
        )
        print(f"   {entry.agent_name}: {entry.status} ({duration})")


if __name__ == "__main__":
    asyncio.run(protocol_demo())

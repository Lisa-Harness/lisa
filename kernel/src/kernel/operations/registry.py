"""Registry for internal operation metadata.

Modes are the only user-facing routing surface. Operations are reusable internal
behaviors discovered from content packs via the ``lisa-content`` MCP server.

The kernel never touches the filesystem directly. The ``lisa-content`` server
scans ``operations/`` subdirectories in all discovered content roots, parses
YAML/metadata, and returns the catalog as JSON. The kernel imports the
implementation module locally using the ``module_path`` field.

Called by: host agent loops (direct action-mode execution)
           kernel.ipsar_fsm (mode binding validation)
"""

from __future__ import annotations

# pylint: disable=global-statement
import asyncio
import logging
import time
from collections.abc import Mapping
from types import MappingProxyType
from typing import Any, Literal

from pydantic import ValidationError

from kernel.approval import (
    ApprovalIdentity,
    ApprovalRequired,
    ApprovalUnavailable,
    build_approval_invocation,
)
from kernel.capability_binding import CapabilityRef
from kernel.context._catalog_sources import CatalogSource
from kernel.function_tools import build_strict_openai_function_tool
from kernel.models import (
    OperationDefinition,
    OperationExecutionContext,
    OperationResult,
    ToolExecutionTelemetry,
    resolve_turn_index,
)
from kernel.telemetry import (
    get_tracer,
    mark_span_failed,
    schedule_telemetry_publish,
    set_span_attributes,
)
from kernel.tools.mcp_client import MCPClientConfig
from kernel.tools.parameter_normalization import (
    describe_validation_failure,
    normalize_payload,
)
from kernel.tools.registry import project_execution_floor

logger = logging.getLogger(__name__)
EMPTY_PACK_CONFIGURATION: Mapping[str, Any] = MappingProxyType({})

#: Optional in-process catalog source injected by the host (Slice B). When
#: ``None`` the configured stdio server is used.
_operation_catalog_source: CatalogSource | None = None

__all__ = [
    "build_operation_tool_schemas",
    "execute_operation",
    "get_operation_catalog",
    "is_known_tool",
    "mode_completion_effects",
    "register_operation_mcp",
]

_OPERATION_TRACER = get_tracer("kernel.operations")

_FRONT_MATTER_DELIMITER = "---"

# The lisa-content MCP server config, injected by the host at startup.
# When None, the operation catalog cannot be loaded.
_operation_mcp_config: MCPClientConfig | None = None


class OperationValidationError(ValueError):
    """Raised when an operation folder or definition violates registry invariants."""


class OperationExecutionError(RuntimeError):
    """Raised when an operation cannot be resolved or executed."""


class OperationApprovalError(OperationExecutionError, ApprovalUnavailable):
    """Raised when an operation cannot consume the supplied approval receipt."""


class OperationTimeoutError(OperationExecutionError):
    """Raised when an operation exceeds its configured ``timeout_seconds``."""


class OperationContentError(OperationExecutionError):
    """Raised when an operation's LLM output is empty, unparseable, or structurally invalid."""


class OperationDegradedError(OperationExecutionError):
    """Raised when an operation completed with warnings (partial / truncated result)."""


def is_known_tool(tool_id: str) -> bool:
    """Return True if the given ID corresponds to a registered internal tool."""
    from kernel.tools.registry import get_tool_catalog

    return tool_id in get_tool_catalog()


def _resolve_tool_catalog() -> dict[str, Any]:
    """Return the effective tool catalog from the MCP-loaded registry."""
    from kernel.tools.registry import get_tool_catalog

    return get_tool_catalog()


def register_operation_mcp(config: MCPClientConfig, source: CatalogSource | None = None) -> None:
    """Inject the ``lisa-catalog`` transport for operation catalog loading.

    Rebuilds and re-validates ``_OPERATION_CATALOG`` immediately by calling
    ``list_operations`` — through the injected in-process ``source`` when
    given, otherwise on the configured stdio server. All filesystem access
    happens behind the transport; the kernel never touches the filesystem
    directly.
    """
    global _operation_mcp_config, _operation_catalog_source, _OPERATION_CATALOG  # noqa: PLW0603
    _operation_mcp_config = config
    _operation_catalog_source = source
    from kernel.context.mcp_catalog import MCPOperationCatalog

    catalog_loader = MCPOperationCatalog(config, source=source)
    _OPERATION_CATALOG = catalog_loader.get_operation_catalog()
    validate_operation_catalog(_OPERATION_CATALOG)


def _build_tool_schemas(tool_ids: list[str]) -> list[dict[str, Any]]:
    """Return filtered tool schemas for one operation from the effective tool catalog."""
    if not tool_ids:
        return []

    catalog = _resolve_tool_catalog()
    schemas: list[dict[str, Any]] = []
    for tool_id in tool_ids:
        definition = catalog.get(tool_id)
        if definition is None:
            continue
        schemas.append(
            build_strict_openai_function_tool(
                name=tool_id,
                description=definition.description,
                parameters_schema=definition.parameters_schema,
            )
        )
    return schemas


def _wrap_declarative_tool_executor(
    definition: OperationDefinition,
    execute_tool_fn: Any,
    capability_binding_provider: Any = None,
) -> Any:
    """Preserve child bindings and enforce declared tools for prompt operations."""
    if execute_tool_fn is None:
        return execute_tool_fn

    allowed_tool_ids = set(definition.tool_ids)

    async def _execute_allowed_tool(tool_id: str, ctx: Any) -> Any:
        if definition.execution_kind == "prompt" and tool_id not in allowed_tool_ids:
            raise OperationExecutionError(
                f"Declarative operation '{definition.operation_id}' cannot call "
                f"undeclared tool '{tool_id}'."
            )
        ctx.capability_binding_provider = capability_binding_provider
        try:
            return await execute_tool_fn(tool_id, ctx)
        finally:
            ctx.capability_binding_provider = None

    return _execute_allowed_tool


def _validate_definition_fields(
    operation_id: str,
    definition: OperationDefinition,
) -> bool:
    """Validate one operation definition's scalar/invariant fields.

    Args:
        operation_id: The registry key being validated.
        definition: The operation definition to check.

    Returns:
        True when the definition is importable and should continue
        field-level validation; False when its implementation module is
        missing and the operation was queued for dropping.

    Raises:
        OperationValidationError: On any invariant violation.
    """
    if getattr(definition.implementation_module, "execute", None) is None:
        raise OperationValidationError(
            f"Operation '{operation_id}' implementation is missing execute(ctx)."
        )
    if definition.max_calls_per_turn < 0:
        raise OperationValidationError(
            "Operation "
            f"'{operation_id}' has invalid max_calls_per_turn={definition.max_calls_per_turn}."
        )
    if definition.timeout_seconds < 0:
        raise OperationValidationError(
            f"Operation '{operation_id}' has invalid timeout_seconds={definition.timeout_seconds}."
        )
    if definition.execution_kind == "prompt":
        if not definition.instruction_markdown_path.strip():
            raise OperationValidationError(
                f"Declarative operation '{operation_id}' is missing instruction_markdown_path."
            )
        if not definition.instruction_body.strip():
            raise OperationValidationError(
                f"Declarative operation '{operation_id}' must have a non-empty markdown body."
            )
        if definition.completion_max_tokens < 1:
            raise OperationValidationError(
                f"Declarative operation '{operation_id}' has invalid "
                f"completion_max_tokens={definition.completion_max_tokens}."
            )
    return True


def validate_operation_catalog(catalog: dict[str, OperationDefinition]) -> None:
    """Validate the operation catalog for basic invariants.

    Runtime operations whose implementation module cannot be imported (e.g.
    the owning pack's Python package is not installed) are dropped from the
    catalog with a warning rather than raising. This lets the rest of the
    catalog validate and function normally when an external pack's content
    root is present but its code isn't importable. Prompt operations that
    fail to build their ``DeclarativeOperationModule`` still raise — that
    indicates a genuine configuration error, not a missing install.
    """
    tool_catalog = _resolve_tool_catalog() or None
    # Collect unimportable runtime operations to drop after iteration.
    unimportable: list[str] = []
    for operation_id, definition in catalog.items():
        if operation_id != definition.operation_id:
            raise OperationValidationError(
                "Operation registry key "
                f"'{operation_id}' does not match operation_id '{definition.operation_id}'."
            )
        if not definition.description.strip():
            raise OperationValidationError(
                f"Operation '{operation_id}' must have a non-empty description."
            )
        if definition.implementation_module is None:
            if definition.execution_kind == "prompt":
                raise OperationValidationError(
                    f"Operation '{operation_id}' has no implementation module."
                )
            logger.warning(
                "Operation '%s' implementation module could not be imported; "
                "dropping from catalog (install the owning pack to enable it).",
                operation_id,
            )
            unimportable.append(operation_id)
            continue
        _validate_definition_fields(operation_id, definition)
        if tool_catalog is not None:
            for tool_id in definition.tool_ids:
                if tool_id not in tool_catalog:
                    raise OperationValidationError(
                        f"Operation '{operation_id}' references unknown tool '{tool_id}'."
                    )
    # Drop unimportable runtime operations after iteration (dict mutation
    # during iteration is not safe).
    for operation_id in unimportable:
        del catalog[operation_id]


_PROVIDER_PREFIX = "lisa-pack-"


def _provider_slug(raw: str) -> str:
    """Normalize a provider id for same-pack comparison.

    Strips the ``lisa-pack-``/``lisa_pack-`` distribution prefix and lower-cases
    so that a capability's inferred provider id (e.g. ``coding``, from the
    pack directory name) matches the mode's ``mode_provider_id``
    (e.g. ``lisa-pack-coding``, the full distribution name). Without this,
    every same-pack reference would be misflagged as cross-pack because the
    SDK infers provider ids from directory names while ``mode_provider_id``
    carries the full package name.
    """
    from kernel.extension_names import normalize_pack_name

    value = normalize_pack_name(raw or "")
    return value.removeprefix(_PROVIDER_PREFIX)


def validate_export_boundaries(
    operation_catalog: dict[str, OperationDefinition] | None = None,
) -> None:
    """Reject cross-pack references to non-exported capabilities.

    A capability (operation or tool) owned by one pack may be referenced by a
    mode in another pack only when the capability's ``exportable`` flag is
    True. Otherwise the capability is private to its owning pack. This is a
    generic rule over ``provider_id`` and ``exportable`` — the kernel never
    names capability ids.

    Iterates every mode in the workflow catalog and checks each id in its
    ``allowed_operation_ids``, ``allowed_tool_ids``, and lifecycle bindings
    (``entry_operation_ids`` / ``pre_turn_operation_ids`` /
    ``post_turn_operation_ids``) against the owning capability's
    ``exportable`` flag. A reference is allowed when the capability's
    provider matches the mode's provider, or the capability is exported, or
    the capability is not in the catalog (deferred to the existing
    "unknown tool" check).

    Args:
        operation_catalog: Optional pre-resolved operation catalog. When
            omitted, ``get_operation_catalog()`` is used. The tool catalog is
            always resolved via the tool registry.

    Raises:
        OperationValidationError: If a mode references a non-exported
            capability owned by a different pack.
    """
    # pylint: disable=import-outside-toplevel
    from kernel.ipsar_fsm import get_workflow_catalog
    from kernel.tools.registry import get_tool_catalog

    ops = operation_catalog if operation_catalog is not None else get_operation_catalog()
    tools = get_tool_catalog() or {}
    try:
        modes = get_workflow_catalog()
    except RuntimeError:
        # Catalog not loaded yet (e.g. during early unit tests). Nothing to
        # validate; the check runs again once the workflow catalog is live.
        return

    for mode in modes.values():
        mode_provider = _provider_slug(mode.mode_provider_id)
        referenced_op_ids = set(
            mode.allowed_operation_ids
            + mode.entry_operation_ids
            + mode.pre_turn_operation_ids
            + mode.post_turn_operation_ids
        )
        # Loud failure: a mode with an unresolved ``mode_provider_id`` (author
        # omitted it AND SDK content-root inference returned "") would otherwise
        # silently flag *every* referenced capability as cross-pack, because
        # any non-empty ``op_provider != mode_provider`` is True. Fail fast with
        # a clear startup error instead of producing wrong export-boundary results.
        has_any_reference = bool(referenced_op_ids or mode.allowed_tool_ids)
        if has_any_reference and not mode_provider:
            raise OperationValidationError(
                f"Mode '{mode.mode_id}' has an empty 'mode_provider_id' but "
                "references capabilities. Set `mode_provider_id` in the mode's "
                "front matter, or ensure the SDK content-root path allows "
                "provider-id inference (pack directory name)."
            )
        for op_id in referenced_op_ids:
            op = ops.get(op_id)
            if op is None:
                continue  # unknown-id check is owned by validate_operation_catalog
            op_provider = _provider_slug(op.owner_id)
            if op_provider and op_provider != mode_provider and not op.exportable:
                raise OperationValidationError(
                    f"Mode '{mode.mode_id}' (provider '{mode_provider}') "
                    f"references operation '{op_id}' (provider '{op_provider}') "
                    "which is not exported. Set `exportable: true` on the "
                    "operation or remove the cross-pack reference."
                )
        for tool_id in mode.allowed_tool_ids:
            tool = tools.get(tool_id)
            if tool is None:
                continue
            tool_provider = _provider_slug(tool.owner_id)
            if (
                tool_provider
                and tool_provider != mode_provider
                and not getattr(tool, "exportable", False)
            ):
                raise OperationValidationError(
                    f"Mode '{mode.mode_id}' (provider '{mode_provider}') "
                    f"references tool '{tool_id}' (provider '{tool_provider}') "
                    "which is not exported. Set `exportable: true` on the "
                    "tool or remove the cross-pack reference."
                )


_OPERATION_CATALOG: dict[str, OperationDefinition] = {}


def get_operation_catalog() -> dict[str, OperationDefinition]:
    """Return the internal operation catalog.

    The catalog is populated by ``register_operation_mcp()`` at startup. If
    it has not been registered, returns an empty dict — callers that need
    operations should ensure the host called ``register_operation_mcp()``.
    """
    return _OPERATION_CATALOG


def _is_operation_allowed_for_mode(
    *,
    operation_id: str,
    definition: OperationDefinition,
    mode_id: str,
) -> bool:
    """Return whether one operation can execute for the given mode.

    Permissions are sourced from two places:
    1) Per-operation ``mode_allowlist`` in colocated ``*/operations/**/*.yml`` files.
    2) Mode-owned operation bindings declared in loaded ``*/modes/*/_mode.md`` files.

    Mode-owned bindings are treated as authoritative for mode execution so
    stale operation-level allowlists do not break chat/action/workflow routing.
    """
    if not mode_id:
        return True

    if definition.mode_allowlist and mode_id in definition.mode_allowlist:
        return True

    # pylint: disable=import-outside-toplevel
    from kernel.ipsar_fsm import get_workflow_catalog

    mode = get_workflow_catalog().get(mode_id)
    if mode:
        mode_bound_operation_ids = set(
            mode.entry_operation_ids
            + mode.pre_turn_operation_ids
            + mode.post_turn_operation_ids
            + mode.allowed_operation_ids
        )
        if operation_id in mode_bound_operation_ids:
            return True

    return not definition.mode_allowlist


def _is_operation_bound_to_mode(
    *,
    operation_id: str,
    definition: OperationDefinition,
    mode_id: str,
) -> bool:
    """Return whether an operation is explicitly bound to the given mode.

    Stricter than :func:`_is_operation_allowed_for_mode`: only returns True
    when the operation is in the mode's bound operation IDs or the
    operation's own ``mode_allowlist``. The default fallback (operations
    with no ``mode_allowlist`` are allowed everywhere) is suppressed.

    Used when the mode's ``tools_authoritative`` flag is True.
    """
    if not mode_id:
        return True

    if definition.mode_allowlist and mode_id in definition.mode_allowlist:
        return True

    # pylint: disable=import-outside-toplevel
    from kernel.ipsar_fsm import get_workflow_catalog

    mode = get_workflow_catalog().get(mode_id)
    if mode:
        mode_bound_operation_ids = set(
            mode.entry_operation_ids
            + mode.pre_turn_operation_ids
            + mode.post_turn_operation_ids
            + mode.allowed_operation_ids
        )
        if operation_id in mode_bound_operation_ids:
            return True

    return False


def _owner_is_active(definition: OperationDefinition, active_owner_ids: frozenset[str]) -> bool:
    """Return whether an operation's owner pack is in the active set.

    Matches both id forms the catalog carries: the full distribution name
    (``lisa-pack-memory``) and the bare directory slug (``memory``) —
    site-packages content roots lack the root ``pyproject`` the package
    inference prefers, so either form can appear as ``owner_id``. An
    operation with no owner id (kernel-owned) is always active: the filter
    exists for pack-owned operations whose backends never compiled.
    """
    owner = str(getattr(definition, "owner_id", "") or getattr(definition, "pack_id", "") or "")
    if not owner:
        return True
    # lazy: breaks cycle with kernel.extension_names (catalog scan order)
    from kernel.extension_names import normalize_pack_name

    normalized = normalize_pack_name(owner)
    bare = normalized.removeprefix("lisa-pack-")
    # Normalize the filter set symmetrically: the host may hand either id
    # form (full distribution name or bare slug), and the catalog may carry
    # either form as owner_id. Both sides must reduce to the same canonical
    # pair or an active pack is silently dropped over an id-form mismatch.
    for candidate in active_owner_ids:
        if not candidate:
            continue
        candidate_normalized = normalize_pack_name(candidate)
        if candidate_normalized in (normalized, bare):
            return True
        candidate_bare = candidate_normalized.removeprefix("lisa-pack-")
        if candidate_bare in (normalized, bare):
            return True
    return False


def build_operation_tool_schemas(
    mode_id: str,
    *,
    tools_authoritative: bool = True,
    active_owner_ids: frozenset[str] | None = None,
) -> list[dict[str, Any]]:
    """Build OpenAI tool schemas for every operation allowed in the given mode.

    Operations are advertised to the LLM directly from the in-process catalog
    (not through an MCP subprocess). Each schema is built with
    :func:`build_strict_openai_function_tool` so the model sees the
    operation's real ``Parameters`` Pydantic model — not an
    ``arguments_json`` wrapper.

    Returns an empty list if the catalog is empty or no operations are
    allowed for the mode.

    When ``tools_authoritative`` is True, only operations explicitly bound
    to the mode (via ``allowed_operation_ids``, ``entry_operation_ids``,
    ``pre_turn_operation_ids``, or ``post_turn_operation_ids``) or listed
    in the operation's own ``mode_allowlist`` are advertised. The default
    fallback (operations with no ``mode_allowlist`` are allowed everywhere)
    is suppressed.

    An operation without a ``Parameters`` model still advertises with an
    empty-arguments schema (``build_strict_openai_function_tool`` falls
    back to its internal empty-parameter model). Skipping such operations
    here — while the completion contract (``mode_completion_effects``)
    still requires them — was the 2026-09-23 finances incident: every
    finances op was mode-bound and invocable but silently invisible to the
    model, which then degraded to hand-building work with whatever tools
    it COULD see. Advertisement and the completion contract must not
    diverge on schema-less operations.

    ``active_owner_ids`` is the session's active-pack owner filter, injected
    by the host. The catalog is process-global — populated by the
    content/catalog child's entry-point scan over every *installed* pack —
    while activation is per-session, so operations of a pack the session did
    not activate still appear here and then fail at dispatch with a
    "not registered" backend error (2026-11-02 WiDWebsite profile: memory
    operations live, ``lisa-memory`` never compiled, writes lost). When
    given, an operation whose owner is not in the set is not advertised.
    ``None`` (the default) keeps the historical behavior: every catalog
    operation passes the mode gates. Owner ids are matched in both forms
    the catalog carries — the full distribution name and the bare slug —
    via the same normalization the runtime's activation check uses, so
    the filter never silently drops an active pack over an id-form
    mismatch. The set is consumed per call and never stored: this function
    must not mutate shared catalog state, which would leak one session's
    activation set into another.
    """
    catalog = get_operation_catalog()
    schemas: list[dict[str, Any]] = []
    for operation_id, definition in catalog.items():
        if active_owner_ids is not None and not _owner_is_active(definition, active_owner_ids):
            continue
        if tools_authoritative:
            if not _is_operation_bound_to_mode(
                operation_id=operation_id,
                definition=definition,
                mode_id=mode_id,
            ):
                continue
        elif not _is_operation_allowed_for_mode(
            operation_id=operation_id,
            definition=definition,
            mode_id=mode_id,
        ):
            continue
        schemas.append(
            build_strict_openai_function_tool(
                name=operation_id,
                description=definition.description or f"Execute {operation_id}.",
                parameters_schema=definition.parameters_schema,
            )
        )
    return schemas


def mode_completion_effects(  # noqa: C901  (was 13 pre-2026-09-07 fix; +1 branch for the op-id mislisted-as-tool demotion pass)
    mode_id: str,
    *,
    mcp_pool: Any = None,
) -> set[str]:
    """Return the side-effecting capability IDs a child running ``mode_id`` must invoke.

    The single canonical source of truth for "which tools prove this mode's
    child completed its work." Replaces the old
    ``_fork_mode_action_tool_ids`` (``kernel.turn_phases._fork``), which read
    only the mode's ``authored_allowed_*`` front-matter lists and missed any
    operation or tool admitted via its own ``mode_allowlist`` — the cross-pack
    pattern the markdown / letta / okf packs use. This resolver reads the same
    explicit bindings :func:`build_operation_tool_schemas` advertises, so the
    advertiser and the child-turn validator never diverge.

    The set is the union of:

    - The mode's *authored* ``allowed_operation_ids`` / ``allowed_tool_ids``
      filtered by ``effect in ("write", "external_write")``. Authored
      (front-matter) bindings are the mode author's declaration of the tools
      that land the mode's work.
    - Operations and tools whose own ``mode_allowlist`` contains ``mode_id``
      AND whose ``effect`` is ``write`` or ``external_write``. These are
      *explicitly bound* to the mode (the capability author chose to serve it)
      even though they are absent from the mode's front-matter lists.

    Excluded:

    - Capabilities admitted via ``default_available`` (ambient — the mode
      inherited them, it did not declare them; ``recall_memory`` in a chat-only
      mode is not a completion requirement). This preserves the original
      intent of the ``authored_*`` vs effective split without conflating
      *ambient* with *op-owned binding* (the 2026-08-04 audit finding 4.2).
    - Read-effect capabilities (``read``, ``execute``). A reasoning mode whose
      authored tool is ``web_search`` (read) legitimately completes without
      side effects — its output is the response text.

    Unknown (unresolvable) capabilities: when ``mcp_pool`` is supplied, an
    unresolvable authored tool is resolved against the pool's
    ``tool_spec(tool_id).read_only_hint`` — a server-declared read-only MCP
    tool (e.g. ``memory.search``) is NOT a completion requirement. When the
    pool is unavailable (tests, early startup) or the spec is unknown, the
    capability is assumed ``write`` (the conservative default; matches the
    ``ToolDefinition.effect`` / ``OperationDefinition.effect`` default). This
    closes the 2026-08-07 recall-block: the old "include unknown" fallback
    added read-only MCP aliases (``memory.search``/``memory.list``) to a
    mode's write contract, blocking legitimate recall-only turns as
    "hallucinated success".

    Returns an empty set for unknown modes, chat-only modes, and modes whose
    explicit bindings are all read-effect. An empty set means "no
    side-effecting completion contract" — the child is ``complete`` on any
    clean exit (the ``ponder`` / ``default`` case).
    """
    if not mode_id:
        return set()
    # Lazy import: breaks cycle with kernel.ipsar_fsm (catalog load path).
    from kernel.ipsar_fsm import (
        get_workflow_catalog,  # lazy: breaks cycle with ipsar_fsm
    )
    from kernel.tools.registry import (
        get_tool_catalog,  # lazy: defers tool registry startup cost
    )

    mode = get_workflow_catalog().get(mode_id)
    if mode is None:
        return set()
    result: set[str] = set()
    # 1) Authored operation bindings filtered by declared effect. Operations
    #    are in-process; an unresolvable operation id is unknown and assumed
    #    write (the OperationDefinition default).
    op_catalog = get_operation_catalog()
    for op_id in mode.authored_allowed_operation_ids:
        op_def = op_catalog.get(op_id)
        if op_def is None:
            result.add(op_id)
            continue
        effect = str(getattr(op_def, "effect", "write") or "write")
        if effect in ("write", "external_write"):
            result.add(op_id)
    # 1b) Authored TOOL bindings that name a resolvable read-effect OPERATION.
    #    Operations and tools live in separate catalogs (in-process behaviors
    #    vs MCP-dispatched tools), but a mode author can list an operation id
    #    under ``allowed_tool_ids`` — the 2026-09-07 shell incident listed the
    #    bwrap pack's read-only ``layers_list`` operation there. Step 2 could
    #    not resolve it in the tool catalog, fell through to the conservative
    #    write default, and shell acquired a phantom write contract: every
    #    summarize-only turn (no layers_list call) was blocked as a
    #    hallucinated success by the write-contract backstop, and the backstop
    #    then synthesized a doomed ``layers_list`` dispatch. The operation
    #    catalog is authoritative for an id that names an operation: read /
    #    execute effect means it can never be a write-completion requirement.
    #    Runs AFTER step 2 so the demotion cannot be overwritten by step 2's
    #    conservative re-add of the same unresolvable id.
    # 2) Authored tool bindings filtered by declared effect. An unresolvable
    #    tool is an MCP alias (not in the in-process catalog); resolve it via
    #    the pool's ``read_only_hint`` when available. A server-declared
    #    read-only MCP tool is NOT a completion requirement. Without a pool
    #    (or an unknown spec) the tool is assumed write — pack authors MUST
    #    declare ``effect: read`` on read-only tools, or the MCP server MUST
    #    declare ``read_only_hint`` (see docs/PACK_AUTHORING.md).
    tool_catalog = get_tool_catalog() or {}
    for tool_id in mode.authored_allowed_tool_ids:
        tool_def = tool_catalog.get(tool_id)
        if tool_def is None:
            if _mcp_tool_is_read_only(mcp_pool, tool_id):
                continue
            result.add(tool_id)
            continue
        effect = str(getattr(tool_def, "effect", "write") or "write")
        if effect in ("write", "external_write"):
            result.add(tool_id)
    for tool_id in mode.authored_allowed_tool_ids:
        op_def = op_catalog.get(tool_id)
        if op_def is not None and str(getattr(op_def, "effect", "write") or "write") not in (
            "write",
            "external_write",
        ):
            result.discard(tool_id)
    # 3) Operations explicitly bound via their own ``mode_allowlist``.
    result.update(_mode_allowlist_write_ops(op_catalog, mode_id))
    # 4) Tools explicitly bound via their own ``mode_allowlist``.
    result.update(_mode_allowlist_write_tools(tool_catalog, mode_id))
    return result


def _mcp_tool_is_read_only(mcp_pool: Any, tool_id: str) -> bool:
    """Return True when the pool declares ``tool_id`` read-only.

    Resolves the MCP tool spec via ``pool.tool_spec(tool_id)`` and reads its
    ``read_only_hint``. Returns False when the pool is None, the accessor is
    absent, the spec is unknown, or the hint is not set — the caller then
    treats the tool as a potential write (the conservative default).
    """
    if mcp_pool is None:
        return False
    spec_fn = getattr(mcp_pool, "tool_spec", None)
    if spec_fn is None:
        return False
    try:
        spec = spec_fn(tool_id)
    except Exception:  # pylint: disable=broad-except
        return False
    if spec is None:
        return False
    return bool(getattr(spec, "read_only_hint", False))


def _mode_allowlist_write_ops(
    op_catalog: dict[str, OperationDefinition],
    mode_id: str,
) -> set[str]:
    """Return write-effect operations whose ``mode_allowlist`` binds them to ``mode_id``.

    Excludes ``default_available`` (ambient) operations. Shared with
    :func:`mode_completion_effects` to keep its McCabe complexity bounded.
    """
    result: set[str] = set()
    for op_id, op_def in op_catalog.items():
        if not op_def.mode_allowlist or mode_id not in op_def.mode_allowlist:
            continue
        if op_def.default_available:
            continue  # ambient — not a completion requirement
        effect = str(getattr(op_def, "effect", "write") or "write")
        if effect in ("write", "external_write"):
            result.add(op_id)
    return result


def _mode_allowlist_write_tools(
    tool_catalog: dict[str, Any],
    mode_id: str,
) -> set[str]:
    """Return write-effect tools whose ``mode_allowlist`` binds them to ``mode_id``.

    Excludes ``default_available`` (ambient) tools. Shared with
    :func:`mode_completion_effects` to keep its McCabe complexity bounded.
    """
    result: set[str] = set()
    for tool_id, tool_def in tool_catalog.items():
        tool_mode_allowlist = getattr(tool_def, "mode_allowlist", None)
        if not tool_mode_allowlist or mode_id not in tool_mode_allowlist:
            continue
        if getattr(tool_def, "default_available", False):
            continue  # ambient
        effect = str(getattr(tool_def, "effect", "write") or "write")
        if effect in ("write", "external_write"):
            result.add(tool_id)
    return result


def _build_completion_audit(
    operation_id: str,
    ctx: OperationExecutionContext,
) -> Any | None:
    """Derive the host adapter's completion-audit context for one dispatch.

    Returns ``None`` when the host stamped no ``request_recorder`` — the
    host never wired durable recording, so the dispatch keeps the previous
    unrecorded behavior rather than raising at dispatch time. Recording
    without telemetry (no event bus) still archives the request; telemetry
    without recording (bus but no recorder) publishes no ``model.request``
    row, because the row's ``request_ref`` would point at nothing.
    """
    recorder = ctx.request_recorder
    if recorder is None:
        return None
    from kernel.call_identity import mint_call_id
    from kernel.seams.host_adapter import CompletionAuditContext

    # One off-turn completion is one call, so it gets its own ``call_id``
    # (Evidence Envelope §2). Minting here rather than reusing the context's
    # field means two completions made by one operation dispatch stay
    # distinguishable, which is the same reason the turn loop mints per call.
    off_turn_call_id = mint_call_id()
    return CompletionAuditContext(
        record_request=recorder,
        event_bus=ctx.event_bus,
        operation_id=operation_id,
        turn_index=resolve_turn_index(getattr(ctx, "turn_index", None)),
        user_slug=str(getattr(ctx, "user_slug", "") or ""),
        thread_store_slug=str(getattr(ctx, "thread_store_slug", "") or ""),
        call_id=off_turn_call_id,
        dispatch_id=str(getattr(ctx, "dispatch_id", "") or ""),
        record_response=ctx.response_recorder,
    )


def _rebuild_host_with_tool_wrapper(
    definition: OperationDefinition,
    ctx: OperationExecutionContext,
) -> None:
    """Wrap the host's execute_tool with the declarative allowlist on ``ctx``.

    Wraps the host's execute_tool with the per-operation allowlist, then
    rebuilds the typed host seam so ``ctx.host.execute_tool`` routes through
    the wrapper. The other host methods (complete, resolve_model,
    read_authored_text, etc.) are preserved from the existing host.
    """
    from kernel.seams.host_adapter import build_callable_host

    _existing_host = ctx.host
    _wrapped_tool_fn = _wrap_declarative_tool_executor(
        definition,
        _existing_host.execute_tool if _existing_host is not None else None,
        ctx.capability_binding_provider,
    )
    ctx.host = build_callable_host(
        complete_fn=_existing_host._complete_fn if _existing_host is not None else None,
        resolve_model_fn=_existing_host._resolve_model_fn if _existing_host is not None else None,
        read_authored_text_fn=_existing_host._read_authored_text_fn
        if _existing_host is not None
        else None,
        execute_tool_fn=_wrapped_tool_fn,
        execute_operation_fn=_existing_host._execute_operation_fn
        if _existing_host is not None
        else None,
        generate_image_fn=_existing_host._generate_image_fn if _existing_host is not None else None,
        introspect_fn=_existing_host._introspect_fn if _existing_host is not None else None,
        delegate_fn=_existing_host._delegate_fn if _existing_host is not None else None,
        fork_fn=_existing_host._fork_fn if _existing_host is not None else None,
        # Preserve the provider-gateway seam. The production host sets
        # ``complete=None`` and routes completion through the gateway; without
        # this carry-through, ``ctx.host.complete`` falls back to the noop
        # ``_complete_fn`` and operations fail with ``TurnHooks.complete is
        # required``.
        gateway_provider_fn=(
            _existing_host._gateway_provider_fn if _existing_host is not None else None
        ),
        # Durable off-turn request recording: every operation dispatch
        # rebuilds its host here, so this is where the audit wiring attaches.
        # A host that stamps no ``request_recorder`` keeps the previous
        # unrecorded behavior (audit=None).
        audit=_build_completion_audit(definition.operation_id, ctx),
    )


def _emit_operation_telemetry(
    operation_id: str,
    ctx: OperationExecutionContext,
    span: Any,
    t0: float,
    *,
    status: Literal["success", "error", "timeout"],
    err_msg: str | None,
) -> None:
    """Emit span attributes and best-effort event-bus telemetry for one operation.

    Fire-and-forget telemetry on the EventBus (topic, payload) contract.
    Strictly best-effort: a publish failure must never replace the
    operation's own result/exception, so the coroutine is wrapped before
    scheduling — a synchronous raise here would otherwise surface from the
    ``finally`` block and mask the real dispatch outcome (2026-09-08
    fetch_page incident).
    """
    duration_ms = int((time.perf_counter() - t0) * 1000)
    set_span_attributes(
        span,
        {
            "lisa.status": status,
            "lisa.duration_ms": duration_ms,
            "lisa.error_message": err_msg,
        },
    )
    if ctx.event_bus:
        event = ToolExecutionTelemetry(
            target_id=operation_id,
            target_type="operation",
            status=status,
            duration_ms=duration_ms,
            error_message=err_msg,
            turn_index=resolve_turn_index(getattr(ctx, "turn_index", None)),
            # Execution identity and lineage (Evidence Envelope §4), stamped
            # exactly like ``turn_index``: an operation's dispatch row must
            # name the execution it belonged to and, for a child turn, the
            # turn and dispatch that spawned it.
            turn_id=getattr(ctx, "turn_id", "") or None,
            parent_turn_id=getattr(ctx, "parent_turn_id", "") or None,
            parent_dispatch_id=getattr(ctx, "parent_dispatch_id", "") or None,
            user_slug=ctx.user_slug,
            thread_store_slug=getattr(ctx, "thread_store_slug", "") or None,
            normalized_fields=list(ctx.normalized_fields) if ctx.normalized_fields else None,
        )
        schedule_telemetry_publish(
            ctx.event_bus,
            "tool.telemetry",
            event.model_dump(mode="json"),
            source=f"operation:{operation_id}",
        )


def _normalize_operation_result(
    operation_id: str,
    result: Any,
) -> OperationResult:
    """Coerce an operation's raw return value into an OperationResult.

    Logs a warning when the operation reported status=error or degraded
    (the result is passed through unchanged either way).
    """
    if isinstance(result, OperationResult):
        if result.status == "error":
            logger.warning(
                "operation '%s' returned status=error: %s",
                operation_id,
                result.error_detail or result.output_text[:200],
            )
        elif result.status == "degraded":
            logger.warning(
                "operation '%s' returned status=degraded: %s",
                operation_id,
                result.error_detail or result.output_text[:200],
            )
        return result
    if isinstance(result, str):
        return OperationResult(output_text=result)
    raise OperationExecutionError(
        f"Operation '{operation_id}' returned unsupported result type {type(result).__name__}."
    )


async def _run_operation_with_telemetry(
    operation_id: str,
    definition: OperationDefinition,
    ctx: OperationExecutionContext,
    execute_fn: Any,
) -> Any:
    """Run one operation under a tracing span with timeout and telemetry.

    Wraps the execute call in the ``operation.execute`` span, applies the
    definition's timeout, marks the span failed and re-raises typed errors
    on failure, and emits span attributes plus best-effort event-bus
    telemetry in the ``finally`` block.

    Raises:
        OperationTimeoutError: When the operation exceeds its timeout.
        OperationExecutionError: When the operation raises.
    """
    with _OPERATION_TRACER.start_as_current_span("operation.execute") as span:
        set_span_attributes(
            span,
            {
                "lisa.target_type": "operation",
                "lisa.target_id": operation_id,
                "lisa.timeout_seconds": definition.timeout_seconds,
                "lisa.mode_id": ctx.mode_id,
            },
        )
        t0 = time.perf_counter()
        status: Literal["success", "error", "timeout"] = "success"
        err_msg: str | None = None
        try:
            if definition.timeout_seconds > 0:
                result = await asyncio.wait_for(execute_fn(ctx), timeout=definition.timeout_seconds)
            else:
                result = await execute_fn(ctx)
            logger.debug(
                "operation '%s' succeeded in %dms",
                operation_id,
                int((time.perf_counter() - t0) * 1000),
            )
            return result
        except TimeoutError as exc:
            logger.error(
                "operation '%s' timed out after %ss",
                operation_id,
                definition.timeout_seconds,
            )
            status = "timeout"
            err_msg = f"Timed out after {definition.timeout_seconds}s"
            mark_span_failed(span, exc)
            raise OperationTimeoutError(f"Operation '{operation_id}' timed out") from exc
        except ApprovalRequired:
            raise
        except Exception as exc:  # pylint: disable=broad-except
            logger.error("operation '%s' failed: %s", operation_id, exc)
            status = "error"
            err_msg = f"{type(exc).__name__}: {exc}"
            mark_span_failed(span, exc)
            raise OperationExecutionError(f"Operation '{operation_id}' failed: {err_msg}") from exc
        finally:
            _emit_operation_telemetry(operation_id, ctx, span, t0, status=status, err_msg=err_msg)


async def execute_operation(
    operation_id: str,
    ctx: OperationExecutionContext,
) -> OperationResult:
    """Execute one internal operation by ID and return its structured result."""
    definition = _OPERATION_CATALOG.get(operation_id)
    if definition is None:
        _publish_rejection_telemetry(ctx, operation_id, f"Unknown operation '{operation_id}'.")
        raise OperationExecutionError(f"Unknown operation '{operation_id}'.")
    if not _is_operation_allowed_for_mode(
        operation_id=operation_id,
        definition=definition,
        mode_id=ctx.mode_id,
    ):
        _publish_rejection_telemetry(
            ctx,
            operation_id,
            f"Operation '{operation_id}' is not allowed for mode '{ctx.mode_id}'.",
        )
        raise OperationExecutionError(
            f"Operation '{operation_id}' is not allowed for mode '{ctx.mode_id}'."
        )

    ctx.operation_id = operation_id
    ctx.operation_timeout_seconds = definition.timeout_seconds
    _resolve_execution_configuration(definition, ctx)
    provider = ctx.capability_binding_provider
    if provider is not None:
        ctx.execution_floor_for = lambda child_id: project_execution_floor(provider, child_id)
    _validate_parameters(definition, ctx)
    await _require_approval(definition, ctx)

    # Inject preferred model from definition, then consult the model
    # router (when wired) for an operation-scoped override. A router rule
    # that matches ``route.operation_id`` and carries ``use: <model_id>``
    # wins over the definition's authored ``preferred_model_id``. Fallback
    # decisions are ignored so the authored value is respected when no
    # explicit rule matches — the router's ``fallback`` is a turn-loop
    # concept, not an operation default.
    ctx.preferred_model_id = _resolve_operation_model(definition, ctx)
    ctx.tool_schemas = _build_tool_schemas(definition.tool_ids)
    _rebuild_host_with_tool_wrapper(definition, ctx)
    ctx.capability_binding_provider = None
    module = definition.implementation_module
    if module is None:
        raise OperationExecutionError(f"Operation '{operation_id}' has no implementation module.")

    execute_fn = getattr(module, "execute", None)
    if execute_fn is None:
        raise OperationExecutionError(f"Operation '{operation_id}' is missing async execute(ctx).")

    result = await _run_operation_with_telemetry(operation_id, definition, ctx, execute_fn)
    return _normalize_operation_result(operation_id, result)


def _resolve_operation_model(
    definition: OperationDefinition,
    ctx: OperationExecutionContext,
) -> str | None:
    """Resolve the preferred model id for an operation, consulting the router.

    Precedence:
    1. Model router (when wired on ``ctx.model_router``) — a rule matching
       ``route.operation_id`` with a ``use: <model_id>`` action wins.
    2. Definition's authored ``preferred_model_id``.

    When no rule matches the router returns ``None`` and the authored value
    stands — operation-scoped consultations have no fallback, so the
    router's turn-loop rules never silently change an operation's model.
    """
    router = ctx.model_router
    if router is not None:
        from kernel.seams.protocols import RouterDecision, RouterRequest

        authored = definition.preferred_model_id or ""
        req = RouterRequest(
            default_model_id=authored or "default",
            iteration=1,
            tool_calls_so_far=0,
            budget_remaining=None,
            query=ctx.query or "",
            mode_id=ctx.mode_id or "",
            operation_id=definition.operation_id,
        )
        try:
            decision = router.choose(req)
        except Exception:  # pylint: disable=broad-except
            logger.warning(
                "model_router.choose failed for operation %r",
                definition.operation_id,
                exc_info=True,
            )
            decision = None
        if isinstance(decision, RouterDecision) and decision.model_id.strip():
            logger.debug(
                "router selected model %r for operation %r (rule: %s)",
                decision.model_id,
                definition.operation_id,
                decision.reason,
            )
            return decision.model_id.strip()
    return definition.preferred_model_id


def _resolve_execution_configuration(
    definition: OperationDefinition,
    ctx: OperationExecutionContext,
) -> None:
    """Attach only the target pack's immutable session configuration."""
    # ...existing code...

    provider = ctx.capability_binding_provider
    owner_id = definition.owner_id
    if not owner_id or provider is None:
        ctx.pack_config = EMPTY_PACK_CONFIGURATION
        return
    binding = provider.binding_for(CapabilityRef("operation", definition.operation_id, owner_id))
    if binding is None:
        raise OperationExecutionError(
            f"Operation '{definition.operation_id}' has no active capability binding."
        )
    if binding.owner_id != owner_id:
        raise OperationExecutionError(
            f"Operation '{definition.operation_id}' binding owner does not match its catalog owner."
        )
    ctx.pack_config = binding.configuration


def _validate_parameters(
    definition: OperationDefinition,
    ctx: OperationExecutionContext,
) -> None:
    """Canonicalize structured inputs before execution and policy checks."""

    if definition.parameters_schema is None:
        return
    result = normalize_payload(
        definition.parameters_schema,
        ctx.params,
        target_id=definition.operation_id,
    )
    try:
        parsed = definition.parameters_schema.model_validate(result.payload)
    except ValidationError as exc:
        message = describe_validation_failure(exc)
        _publish_rejection_telemetry(
            ctx,
            definition.operation_id,
            f"Operation '{definition.operation_id}' received invalid parameters: {message}",
            normalized_fields=list(result.normalized_fields) or None,
        )
        raise OperationExecutionError(
            f"Operation '{definition.operation_id}' received invalid parameters: {message}"
        ) from exc
    try:
        parsed = definition.parameters_schema.model_validate(result.payload)
    except Exception as exc:  # pylint: disable=broad-except
        _publish_rejection_telemetry(
            ctx,
            definition.operation_id,
            f"Operation '{definition.operation_id}' received invalid parameters: {exc}",
        )
        raise OperationExecutionError(
            f"Operation '{definition.operation_id}' received invalid parameters: {exc}"
        ) from exc
    ctx.params = parsed.model_dump(mode="json")
    ctx.normalized_fields = list(result.normalized_fields) or None


def _publish_rejection_telemetry(
    ctx: OperationExecutionContext,
    operation_id: str,
    error_message: str,
    *,
    normalized_fields: list[str] | None = None,
) -> None:
    """Publish one ``tool.telemetry`` row for a pre-execution rejection.

    These raises happen before the tracer wrapper installs its telemetry,
    so without this publish the decisions ledger records nothing for a
    rejected dispatch (see the tool registry's twin helper for the
    2026-11-09 incident detail). Fire-and-forget, same contract as the
    post-execution publishes.
    """
    if not ctx.event_bus:
        return
    event = ToolExecutionTelemetry(
        target_id=operation_id,
        target_type="operation",
        status="error",
        duration_ms=0,
        error_message=error_message,
        turn_index=resolve_turn_index(getattr(ctx, "turn_index", None)),
        turn_id=getattr(ctx, "turn_id", "") or None,
        parent_turn_id=getattr(ctx, "parent_turn_id", "") or None,
        parent_dispatch_id=getattr(ctx, "parent_dispatch_id", "") or None,
        user_slug=ctx.user_slug,
        thread_store_slug=getattr(ctx, "thread_store_slug", "") or None,
        normalized_fields=normalized_fields,
        # Dispatch-level join keys (Evidence Envelope §2). A rejected operation
        # dispatch is a dispatch: it carries the same identity the
        # post-execution publish stamps, so the rejection row and the
        # transcript's tool result address each other by tool_call_id.
        dispatch_id=getattr(ctx, "dispatch_id", "") or None,
        tool_call_id=getattr(ctx, "tool_call_id", "") or None,
        call_id=getattr(ctx, "call_id", "") or None,
        iteration=getattr(ctx, "iteration", None),
    )
    schedule_telemetry_publish(
        ctx.event_bus,
        "tool.telemetry",
        event.model_dump(mode="json"),
        source=f"operation:{operation_id}",
    )


async def _require_approval(
    definition: OperationDefinition,
    ctx: OperationExecutionContext,
) -> None:
    """Raise a resumable interruption when an effect requires approval."""

    if not definition.approval_required:
        return
    service = ctx.approval_service
    if service is None:
        raise OperationExecutionError(
            f"Operation '{definition.operation_id}' requires an approval service."
        )
    identity = ApprovalIdentity(
        workspace_id=ctx.workspace_id,
        user_id=ctx.user_id,
        user_slug=ctx.user_slug,
        surface_type=ctx.surface_type,
        surface_id=ctx.surface_id,
        memory_scope=ctx.memory_scope,
        mode_id=ctx.mode_id,
        session_plan_digest=ctx.session_plan_digest,
    )
    invocation = build_approval_invocation(
        target_kind="operation",
        target_id=definition.operation_id,
        pack_id=definition.owner_id,
        effect=definition.effect,
        parameters=ctx.params,
        identity=identity,
        pack_config=ctx.pack_config,
        safe_preview=definition.approval_preview,
    )
    invocation = invocation.model_copy(
        update={
            "turn_index": resolve_turn_index(ctx.turn_index),
            "thread_store_slug": getattr(ctx, "thread_store_slug", "") or "",
            # Dispatch-level join keys (Evidence Envelope §2), stamped like
            # ``turn_index`` and likewise excluded from ``action_digest``.
            "tool_call_id": getattr(ctx, "tool_call_id", "") or "",
            "dispatch_id": getattr(ctx, "dispatch_id", "") or "",
            # Execution identity (Evidence Envelope §4): the durable approval
            # row must join the execution that requested the action, not only
            # its turn position. Excluded from ``action_digest`` too.
            "turn_id": getattr(ctx, "turn_id", "") or "",
        }
    )
    if ctx.approval_request_id:
        receipt = await service.consume(ctx.approval_request_id, invocation)
        if receipt is None:
            raise OperationApprovalError(
                f"Operation '{definition.operation_id}' has no matching usable approval receipt."
            )
        return
    pending = await service.request(invocation)
    raise ApprovalRequired(pending)

"""Resolve pinned work using saved parameters and locally available credentials."""
from collections.abc import Mapping
from contextlib import asynccontextmanager, suppress
from contextvars import ContextVar
from dataclasses import asdict, dataclass, fields, replace
from hashlib import sha256
from typing import Any
from urllib.parse import urlsplit, urlunsplit
from uuid import uuid4

from linguary.adapters.config.settings import LLMSettings, ReadingSettings, CheckSettings, RecoverySettings
from linguary.adapters.llm.logging import LoggingLLMClient
from linguary.adapters.llm.rate_limit import LLMRateLimiter
from linguary.adapters.pronunciation.source import DisabledPronunciationSource, IpaDictPronunciationSource, SOURCE_VERSION
from linguary.application.book_conditions import (
    ConditionsError,
    effective_content_plan_profile as effective_content_plan_profile,
    payload_digest,
    supported_condition_versions,
    validate_prompt_pack_version,
)
from linguary.application.context_builder import snapshot_prompt_templates
from linguary.application.diagnostics import diagnostics_for
from linguary.domain import ProcessingTask, TaskStatus
from linguary.domain.book_conditions import WorkStateError, thaw
from linguary.domain.recovery import CallAttempt
from linguary.domain.llm_log import CallContext, LLMCallStage
from linguary.domain.name_translation import NameTranslationPolicy
from linguary.application.llm_dto import LLMPayloadError
from linguary.application.ports.llm import (
    LLMConfigurationError, LLMContextCapacityError, LLMProviderError, LLMRequestTooLargeError,
    LLMResponseFormatError, LLMTransportError,
)
from linguary.application.recovery import RecoveryError
from linguary.application.translation_policy import require_policy, TranslationPolicyUnavailable


def pronunciation_source_for(conditions, *, injected_source=None):
    if injected_source is not None:
        return injected_source
    if conditions is not None and conditions.payload.get('pronunciation_help_enabled'):
        versions = thaw(conditions.payload.get('pronunciation_versions', {}))
        if versions == {'selection_policy': 3, 'form_rules': 1, 'source': SOURCE_VERSION}:
            return IpaDictPronunciationSource()
    return DisabledPronunciationSource()


def check_settings_from_mapping(raw_checks: Mapping[str, Any]) -> CheckSettings:
    """Build `CheckSettings` from a persisted payload mapping, ignoring unknown keys."""
    allowed = {f.name for f in fields(CheckSettings)}
    kwargs = {key: value for key, value in raw_checks.items() if key in allowed}
    if "extract_scene_visual_facts" not in kwargs:
        kwargs["extract_scene_visual_facts"] = True
    return CheckSettings(**kwargs)


def public_url(value):
    parsed = urlsplit(value)
    hostname = parsed.hostname or ''
    if ':' in hostname:
        hostname = f'[{hostname}]'
    if parsed.port is not None:
        hostname += f':{parsed.port}'
    return urlunsplit((parsed.scheme, hostname, parsed.path, '', ''))


_OPERATIONAL_LLM_FIELDS = (
    'base_url',
    'api_key',
    'proxy_mode',
    'proxy_url',
    'timeout_seconds',
    'requests_per_minute',
    'max_attempts',
    'debug_llm_payloads',
    'input_price_per_mtok',
    'output_price_per_mtok',
    'max_correction_request_bytes',
)


def _operational_llm_overrides(llm: Any) -> dict[str, Any]:
    overrides = {
        name: getattr(llm, name)
        for name in _OPERATIONAL_LLM_FIELDS
        if hasattr(llm, name)
    }
    overrides.setdefault('debug_llm_payloads', False)
    return overrides


def route_snapshot(llm):
    safe_base_url = public_url(llm.base_url)
    identity = {'provider': llm.provider, 'base_url': safe_base_url}
    return {
        'provider': llm.provider,
        'base_url': safe_base_url,
        'proxy': {'mode': llm.proxy_mode},
        'route_id': payload_digest(identity),
    }


def routes_compatible(
    current_route: Mapping[str, Any], pinned_route: Mapping[str, Any]
) -> bool:
    provider = current_route.get('provider')
    if not provider:
        return False
    return (provider, current_route.get('base_url')) == (
        pinned_route.get('provider'),
        pinned_route.get('base_url'),
    )


def conditions_payload(book, settings, revision, profile='content-plan-v3'):
    if profile != 'content-plan-v3':
        raise ConditionsError('conditions_unavailable')
    templates = snapshot_prompt_templates(source_language=book.source_language,
        target_language=book.target_language, reader_level=settings.reading.normalized_level, profile=profile,
        validators_version=3,
        name_translation_policy={'version': 1, 'strategy': settings.reading.name_translation_strategy},
        analysis_contract_version=5,
        extract_scene_visual_facts=settings.checks.extract_scene_visual_facts)
    llm = asdict(settings.llm)
    for key in ('api_key', 'proxy_url', 'base_url'):
        llm.pop(key)
    return {'schema_version': 1, 'name_translation_policy': {'version': 1, 'strategy': settings.reading.name_translation_strategy},
        'pronunciation_help_enabled': False, 'pronunciation_variant': None,
        'source_language': book.source_language, 'target_language': book.target_language,
        'staged_analysis': bool(settings.llm.staged_analysis),
        'reader_level': settings.reading.normalized_level, 'models': {'analysis': settings.llm.effective_analysis_model,
        'analysis_passes': {kind: settings.llm.effective_analysis_pass_model(kind)
                            for kind in ('narrative', 'pedagogical')},
        'processing': settings.llm.effective_processing_model}, 'route': route_snapshot(settings.llm),
        'llm_parameters': llm, 'checks': asdict(settings.checks), 'profile': profile,
        'recovery_policy': asdict(settings.recovery),
        'versions': {'runtime': 1, 'context_builder': 7,
                     'validators': 3,
                     'schemas': 5,
                     'prompts': 9}, 'prompt_templates': templates,
        'prompt_sha256': payload_digest(templates), 'settings_revision': revision}


def assigned_model_for(payload, stage):
    """Use only designated models from this book's immutable conditions."""
    models = payload['models']
    kind = {LLMCallStage.CHAPTER_ANALYSIS_NARRATIVE: 'narrative',
            LLMCallStage.CHAPTER_ANALYSIS_PEDAGOGICAL: 'pedagogical'}.get(stage)
    if kind is not None:
        return models.get('analysis_passes', {}).get(kind) or models['analysis']
    return models['analysis' if stage == LLMCallStage.CHAPTER_ANALYSIS else 'processing']


class BoundTaskQueue:
    """Create a task and its provenance in one transaction before workers can claim it."""
    def __init__(self, queue, service, conditions_id, id_factory=None):
        self.queue, self.service, self.conditions_id = queue, service, conditions_id
        self.id_factory = id_factory or (lambda: str(uuid4()))

    def new_task_id(self):
        """Use the identifier factory shared with the backing queue."""
        return self.id_factory()

    async def enqueue(self, identity):
        with self.service.uow.transaction() as transaction:
            conditions = self.service.require(identity.book_id, transaction=transaction)
            if conditions.id != self.conditions_id:
                raise ConditionsError('conditions_revision_conflict')
            task = transaction.tasks.find_by_identity(identity)
            if task is None:
                task = ProcessingTask(self.id_factory(), identity.book_id, identity.task_type, identity.scope_id,
                    operation_id=identity.operation_id, policy_version=identity.policy_version)
                transaction.tasks.add(task)
            binding = transaction.work.get_binding('task', task.id)
            if binding is None:
                transaction.work.bind('task', task.id, book_id=task.book_id, conditions_id=conditions.id)
            elif binding['conditions_id'] != conditions.id:
                raise ConditionsError('conditions_revision_conflict')
        if getattr(task, 'status', TaskStatus.PENDING) == TaskStatus.PENDING:
            notify = getattr(self.queue, 'notify_work_available', None)
            if callable(notify):
                notify()
        return task

    async def claim_next_pending(self):
        return await self.queue.claim_next_pending()

    async def save(self, task):
        return await self.queue.save(task)

    async def list_running(self):
        return await self.queue.list_running()


_CREATED_PROVENANCE_CLIENTS: ContextVar[list | None] = ContextVar(
    '_created_provenance_clients', default=None
)


class ProvenanceClient:
    """Persist the designated conditions and actual physical response separately."""
    def __init__(self, inner, service, conditions_id, *, limiter: LLMRateLimiter | None = None):
        self.inner, self.service, self.conditions_id = inner, service, conditions_id
        self._limiter = limiter
        self._attempts: ContextVar[tuple[str, ...]] = ContextVar(f'book_attempts_{id(self)}', default=())
        self._responses: ContextVar[tuple[Any, ...]] = ContextVar(f'book_responses_{id(self)}', default=())
        bucket = _CREATED_PROVENANCE_CLIENTS.get()
        if bucket is not None:
            bucket.append(self)

    @property
    def attempts(self):
        return self._attempts.get()

    @property
    def responses(self):
        return self._responses.get()

    def reject_last(self):
        if self.attempts:
            with self.service.uow.transaction() as transaction:
                if transaction.work.get_attempt(self.attempts[-1]).state == 'validated':
                    transaction.work.transition_attempt(self.attempts[-1], 'rejected', expected_state='validated')

    def _require_operation_context(self, transaction, request, context, root=None, scope=None, *, attempt=None):
        try:
            require_policy(context.policy_version)
        except TranslationPolicyUnavailable:
            raise ConditionsError('conditions_unavailable') from None
        if attempt is None:
            attempt = transaction.work.get_attempt(context.attempt_id)
        if root is None:
            root = transaction.work.get_root(context.root_id)
        if scope is None:
            scope = transaction.work.get_scope(context.scope_id)
        expected = thaw(context.to_dict())
        if (attempt is None or root is None or scope is None
                or root.policy_version != context.policy_version
                or root.book_id != request.book_id or attempt.book_id != root.book_id
                or root.conditions_id != self.conditions_id or context.conditions_id != root.conditions_id
                or attempt.conditions_id != root.conditions_id
                or attempt.root_id != root.id or attempt.scope_id != scope.id or scope.root_id != root.id
                or context.ordered_block_ids != scope.ordered_blocks
                or request.scope_id != scope.id or request.ordered_block_ids != scope.ordered_blocks
                or context.task_id != request.task_id or context.run_id != request.run_id
                or context.stage != request.stage.value
                or root.manifest.get('active_run_id') != request.run_id
                or context.prompt_hash != sha256(request.instructions.encode()).hexdigest()
                or any(thaw(attempt.context).get(key) != value for key, value in expected.items())):
            raise ConditionsError('conditions_unavailable')
        return attempt

    def _has_operation_ownership(self, transaction, context, attempt, root=None, scope=None):
        if root is None:
            root = transaction.work.get_root(context.root_id)
        if scope is None:
            scope = transaction.work.get_scope(context.scope_id)
        if root is None or scope is None:
            return False
        return (root.superseded_by is None and root.status in {'pending', 'running'}
            and root.generation == attempt.context.get('root_generation')
            and scope.generation == context.generation and scope.status == 'claimed')

    def _mark_sent_unknown(self, attempt_id):
        with self.service.uow.transaction() as transaction:
            current = transaction.work.get_attempt(attempt_id)
            if current is not None and current.state == 'sent':
                transaction.work.transition_attempt(attempt_id, 'unknown', expected_state='sent')

    def _mark_sent_failed(self, attempt_id):
        with self.service.uow.transaction() as transaction:
            current = transaction.work.get_attempt(attempt_id)
            if current is not None and current.state == 'sent':
                with suppress(WorkStateError):
                    transaction.work.transition_attempt(attempt_id, 'failed', expected_state='sent')

    def _settle_transport(self, attempt_id, error, *, rooted):
        if error.outcome == 'not_sent':
            with self.service.uow.transaction() as transaction:
                with suppress(WorkStateError):
                    transaction.work.rollback_not_sent_attempt(attempt_id)
            return
        if error.outcome == 'known_transient':
            if not rooted:
                self._mark_sent_failed(attempt_id)
            return
        self._mark_sent_unknown(attempt_id)

    def _cancel_created_attempt(self, request):
        context = request.call_context
        if context is None or context.root_id is None:
            return
        with self.service.uow.transaction() as transaction:
            current = transaction.work.get_attempt(context.attempt_id)
            if current is not None and current.state == 'created':
                with suppress(WorkStateError):
                    transaction.work.cancel_unsent_attempt(current.id)

    def _ensure_observation_ready(self, request):
        inner = self.inner
        if getattr(inner, '_observation_failed', False) is True:
            self._cancel_created_attempt(request)
            raise LLMConfigurationError("Запись наблюдения недоступна; новые вызовы остановлены")
        if isinstance(inner, LoggingLLMClient) and request.book_id is not None and request.stage is not None:
            try:
                diagnostics_for(inner.unit_of_work).ensure_available()
            except LLMConfigurationError:
                self._cancel_created_attempt(request)
                raise

    def _prepare_send(self, request):
        self._ensure_observation_ready(request)
        rooted_context = (
            request.call_context
            if request.call_context is not None and request.call_context.root_id is not None
            else None
        )
        gate_error: Exception | None = None
        root_generation: int | None = None
        rooted = False
        with self.service.uow.transaction() as transaction:
            try:
                conditions = self.service.require(request.book_id, transaction=transaction)
                if conditions.id != self.conditions_id:
                    raise ConditionsError('conditions_revision_conflict')
                if rooted_context is not None:
                    context = rooted_context
                    root = transaction.work.get_root(context.root_id)
                    scope = transaction.work.get_scope(context.scope_id)
                    attempt = self._require_operation_context(
                        transaction, request, context, root=root, scope=scope
                    )
                    if attempt.state != 'created' or not self._has_operation_ownership(
                        transaction, context, attempt, root=root, scope=scope
                    ):
                        raise RecoveryError('interrupted', context.root_id)
                    root_generation = root.generation
                    rooted = True
                    transaction.work.mark_attempt_sent(
                        attempt.id, expected_root_generation=root_generation
                    )
                else:
                    rooted = False
                    context = CallContext(conditions_id=conditions.id, task_id=request.task_id, run_id=request.run_id,
                        stage=request.stage.value, scope_id=request.scope_id or request.stage.value,
                        ordered_block_ids=request.ordered_block_ids, attempt_id=str(uuid4()), generation=0,
                        assigned_model=assigned_model_for(conditions.payload, request.stage),
                        prompt_hash=sha256(request.instructions.encode()).hexdigest())
                    request = replace(request, call_context=context)
                    attempt = CallAttempt(context.attempt_id, request.book_id, conditions_id=conditions.id,
                        task_id=request.task_id, run_id=request.run_id, state='sent', ordinal=request.attempt,
                        context={**context.to_dict(), 'designated_models': thaw(conditions.payload['models']),
                                 'route_id': conditions.payload['route']['route_id']})
                    transaction.work.add_attempt(attempt)
            except (RecoveryError, ConditionsError) as error:
                if rooted_context is None:
                    raise
                current_attempt = transaction.work.get_attempt(rooted_context.attempt_id)
                if current_attempt is not None and current_attempt.state == 'created':
                    with suppress(WorkStateError):
                        transaction.work.cancel_unsent_attempt(current_attempt.id)
                if isinstance(error, RecoveryError) and error.reason in {'limit', 'scope_limit'}:
                    current_root = transaction.work.get_root(rooted_context.root_id)
                    if (
                        current_root is not None
                        and current_root.superseded_by is None
                        and current_root.status in {'pending', 'running'}
                    ):
                        with suppress(WorkStateError):
                            transaction.work.stop_root(
                                current_root.id,
                                error.reason,
                                expected_generation=(
                                    root_generation
                                    if root_generation is not None
                                    else current_root.generation
                                ),
                            )
                gate_error = error
        if gate_error is not None:
            raise gate_error
        return request, attempt, rooted

    async def generate(self, request):
        limiter = self._limiter
        if limiter is None:
            return await self._generate(request)
        async with limiter.concurrency_slot():
            try:
                return await self._generate(request)
            except LLMTransportError as error:
                if error.retry_after_seconds is not None:
                    limiter.hold(error.retry_after_seconds)
                raise

    async def _generate(self, request):
        limiter = self._limiter
        if limiter is None:
            request, attempt, rooted = self._prepare_send(request)
        else:
            request, attempt, rooted = await limiter.prepare_dispatch(lambda: self._prepare_send(request))
        context = request.call_context
        try:
            response = await self.inner.generate(request)
        except LLMTransportError as error:
            self._settle_transport(attempt.id, error, rooted=rooted)
            raise
        except LLMRequestTooLargeError:
            if not rooted:
                with self.service.uow.transaction() as transaction:
                    with suppress(WorkStateError):
                        transaction.work.rollback_not_sent_attempt(attempt.id)
            raise
        except (
            LLMResponseFormatError,
            LLMPayloadError,
            LLMContextCapacityError,
            LLMConfigurationError,
            LLMProviderError,
        ):
            if not rooted:
                self._mark_sent_failed(attempt.id)
            raise
        except BaseException:
            self._mark_sent_unknown(attempt.id)
            raise
        with self.service.uow.transaction() as transaction:
            current_attempt = transaction.work.get_attempt(attempt.id)
            valid = current_attempt is not None and current_attempt.state == 'sent'
            if context.root_id is not None:
                root = transaction.work.get_root(context.root_id)
                scope = transaction.work.get_scope(context.scope_id)
                current_attempt = self._require_operation_context(
                    transaction,
                    request,
                    context,
                    root=root,
                    scope=scope,
                    attempt=current_attempt if context.attempt_id == attempt.id else None,
                )
                if response.call_context != context:
                    raise ConditionsError('conditions_unavailable')
                valid = valid and self._has_operation_ownership(
                    transaction, context, current_attempt, root=root, scope=scope
                )
            if valid:
                transaction.work.transition_attempt(attempt.id, 'validated', expected_state='sent',
                    outcome={'schema_version': 1, 'provider': response.provider, 'model': response.model,
                             'call_id': response.call_id})
        self._attempts.set((*self.attempts, attempt.id))
        self._responses.set((*self.responses, response))
        return response


def _collect_context_clients(generation, created=()) -> tuple:
    found = []
    seen = set()

    def _add(candidate) -> None:
        if (
            candidate is not None
            and id(candidate) not in seen
            and isinstance(getattr(candidate, '_attempts', None), ContextVar)
            and isinstance(getattr(candidate, '_responses', None), ContextVar)
        ):
            seen.add(id(candidate))
            found.append(candidate)

    for item in created:
        _add(item)

    def _walk(obj, depth: int) -> None:
        if obj is None or depth < 0:
            return
        _add(obj)
        if depth == 0:
            return
        attrs = getattr(obj, '__dict__', None)
        if isinstance(attrs, dict):
            for val in attrs.values():
                _walk(val, depth - 1)
        for slot in getattr(type(obj), '__slots__', ()):
            if isinstance(slot, str) and hasattr(obj, slot):
                _walk(getattr(obj, slot), depth - 1)

    for root_attr in ('analysis', 'processing', 'regeneration'):
        _walk(getattr(generation, root_attr, None), 4)
    return tuple(found)


@dataclass(slots=True)
class _CachedBookGeneration:
    fingerprint: tuple
    generation: Any
    book_id: str | None = None
    clients: tuple = ()
    active_leases: int = 0
    retired: bool = False
    closed: bool = False


class BookRuntimeResolver:
    def __init__(self, service, runtime, factory):
        self.service, self.runtime, self.factory = service, runtime, factory
        self.supported = {'content-plan-v3': 3}
        self._cache: dict[str, _CachedBookGeneration] = {}
        self._closed: bool = False

    async def _close_entry(self, entry: _CachedBookGeneration) -> None:
        if not entry.closed:
            entry.closed = True
            await entry.generation.configured_client.aclose()

    def _runtime_fingerprint(self, settings) -> tuple:
        llm = settings.llm
        worker = getattr(settings, 'worker', None)
        return (
            llm.base_url,
            getattr(llm, 'proxy_mode', None),
            llm.proxy_url,
            llm.api_key,
            getattr(worker, 'concurrency', None),
            getattr(llm, 'debug_llm_payloads', False),
            getattr(llm, 'timeout_seconds', None),
            getattr(llm, 'requests_per_minute', None),
            getattr(llm, 'max_attempts', None),
            getattr(llm, 'input_price_per_mtok', None),
            getattr(llm, 'output_price_per_mtok', None),
            getattr(llm, 'max_correction_request_bytes', None),
        )

    def validate_route(self, pinned_route: Mapping[str, Any] | None) -> None:
        current = self.runtime.current.settings
        if not current.llm.api_key or not isinstance(pinned_route, Mapping):
            raise ConditionsError('route_unavailable')
        if not routes_compatible(route_snapshot(current.llm), thaw(pinned_route)):
            raise ConditionsError('route_unavailable')

    def settings_for(self, conditions):
        payload = conditions.payload
        marker = payload['prompt_templates'].get('pronunciation_candidates_version')
        if marker is not None and (type(marker) is not int or marker not in {1, 2}
                or not payload.get('pronunciation_help_enabled') or payload.get('source_language') != 'en'
                or not payload['prompt_templates'].get('pronunciation_processing')):
            raise ConditionsError('conditions_unavailable')
        if 'name_translation_policy' in payload:
            try:
                policy = NameTranslationPolicy(**thaw(payload['name_translation_policy']))
            except (TypeError, ValueError):
                raise ConditionsError('conditions_unavailable') from None
        else:
            policy = None
        templates = payload.get('prompt_templates')
        template_values = thaw(templates) if templates is not None else None
        marker = (template_values.get('analysis_contract_version')
                  if isinstance(template_values, dict) else None)
        supported_versions = supported_condition_versions(
            payload.get('profile'),
            reader_level=payload.get('reader_level'),
            english_help=bool(payload.get('english_help', False)),
            analysis_contract_version=marker,
        )
        versions = thaw(payload.get('versions', {}))
        if (payload.get('profile') not in self.supported or not isinstance(versions, dict)
                or any(type(value) is not int for value in versions.values())
                or versions not in supported_versions
                or not isinstance(template_values, dict)):
            raise ConditionsError('conditions_unavailable')
        eff_profile = effective_content_plan_profile(conditions)
        try:
            validate_prompt_pack_version(template_values, effective_profile=eff_profile)
        except ValueError:
            raise ConditionsError('conditions_unavailable') from None
        if payload_digest(payload['prompt_templates']) != payload['prompt_sha256']:
            raise ConditionsError('conditions_unavailable')
        current = self.runtime.current.settings
        if not routes_compatible(route_snapshot(current.llm), thaw(payload['route'])):
            raise ConditionsError('route_unavailable')
        if not current.llm.api_key:
            raise ConditionsError('route_unavailable')
        llm_kwargs: dict[str, Any] = {
            **thaw(payload['llm_parameters']),
            'staged_analysis': payload.get('staged_analysis', False),
            'narrative_analysis_model': payload['models'].get('analysis_passes', {}).get('narrative', ''),
            'pedagogical_analysis_model': payload['models'].get('analysis_passes', {}).get('pedagogical', ''),
            **_operational_llm_overrides(current.llm),
        }
        llm = LLMSettings(**llm_kwargs)
        return replace(current, llm=llm, reading=ReadingSettings(reader_level=payload['reader_level'],
                       name_translation_strategy=policy.strategy.value if policy is not None else 'sound'),
                       checks=check_settings_from_mapping(thaw(payload['checks'])),
                       recovery=RecoverySettings(**thaw(payload.get('recovery_policy', asdict(RecoverySettings())))))

    @asynccontextmanager
    async def lease(self, conditions_id, role):
        if role not in {'analysis', 'processing', 'regeneration'}:
            raise ConditionsError('conditions_unavailable')
        uow = self.service.uow
        with getattr(uow, 'read_transaction', uow.transaction)() as transaction:
            conditions = transaction.work.get_conditions(conditions_id)
            if conditions is None:
                raise ConditionsError('conditions_unavailable')
        settings = self.settings_for(conditions)
        key = getattr(conditions, 'id', conditions_id)
        book_id = getattr(conditions, 'book_id', None)
        runtime_fp = self._runtime_fingerprint(settings)
        fingerprint = (
            getattr(conditions, 'revision', None),
            *runtime_fp,
        )
        to_close: list[_CachedBookGeneration] = []
        for cache_key, cached in tuple(self._cache.items()):
            if cache_key != key and (
                cached.fingerprint[1:] != runtime_fp
                or (book_id is not None and cached.book_id == book_id)
            ):
                cached.retired = True
                if self._cache.get(cache_key) is cached:
                    self._cache.pop(cache_key, None)
                to_close.append(cached)
        entry = self._cache.get(key)
        if (
            entry is not None
            and not entry.retired
            and entry.fingerprint == fingerprint
            and not self._closed
        ):
            entry.active_leases += 1
        else:
            created_clients: list[ProvenanceClient] = []
            token_created = _CREATED_PROVENANCE_CLIENTS.set(created_clients)
            try:
                generation = self.factory(settings, conditions=conditions)
            finally:
                _CREATED_PROVENANCE_CLIENTS.reset(token_created)
            new_entry = _CachedBookGeneration(
                fingerprint=fingerprint,
                generation=generation,
                book_id=book_id,
                clients=_collect_context_clients(generation, created_clients),
                active_leases=1,
            )
            old_entry = self._cache.get(key)
            if old_entry is not None:
                old_entry.retired = True
                self._cache.pop(key, None)
                to_close.append(old_entry)
            if self._closed:
                new_entry.retired = True
            else:
                self._cache[key] = new_entry
            entry = new_entry
        tokens = tuple(
            (client, client._attempts.set(()), client._responses.set(()))
            for client in entry.clients
        )
        try:
            for stale_entry in to_close:
                if stale_entry.active_leases == 0:
                    await self._close_entry(stale_entry)
            yield entry.generation
        finally:
            for client, token_attempts, token_responses in reversed(tokens):
                client._attempts.reset(token_attempts)
                client._responses.reset(token_responses)
            entry.active_leases -= 1
            if not entry.retired:
                latest_fingerprint = (
                    getattr(conditions, 'revision', None),
                    *self._runtime_fingerprint(self.runtime.current.settings),
                )
                if latest_fingerprint != entry.fingerprint:
                    entry.retired = True
                    if self._cache.get(key) is entry:
                        self._cache.pop(key, None)
            if entry.retired and entry.active_leases == 0:
                await self._close_entry(entry)

    async def aclose(self) -> None:
        self._closed = True
        entries = tuple(self._cache.values())
        self._cache.clear()
        for entry in entries:
            entry.retired = True
        for entry in entries:
            if entry.active_leases == 0:
                await self._close_entry(entry)

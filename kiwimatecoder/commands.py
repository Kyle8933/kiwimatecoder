"""Slash command handlers for the REPL."""

from __future__ import annotations

import datetime
import os
import shlex
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from glob import has_magic
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from kiwimatecoder import goal as goal_module
from kiwimatecoder import tools
from kiwimatecoder import media as media_module
from kiwimatecoder import memory as memory_module
from kiwimatecoder.catalog import ModelCatalog, summarize_ids
from kiwimatecoder.config import (
    add_command_rule,
    add_provider,
    apply_model_filter,
    apply_profile,
    clear_always_allowed_tools,
    clear_budget,
    clear_command_rules,
    coerce_reasoning_effort,
    MEDIA_KINDS,
    OUTPUT_STYLES,
    REASONING_EFFORTS,
    TELEMETRY_LEVELS,
    describe_key,
    get_acp,
    get_always_allowed_tools,
    get_budget,
    get_browser,
    get_command_rules,
    get_default_mode,
    get_lsp,
    get_mcp_servers,
    get_memory,
    get_media,
    get_media_model,
    get_model_catalog,
    get_model_filter,
    get_network,
    get_profile,
    get_profiles,
    get_prompt_cache,
    get_provider_config,
    get_provider_model,
    get_remote,
    get_sampling,
    get_sandbox,
    get_shell_config,
    get_subagents,
    get_team,
    get_telemetry,
    get_ui,
    get_update,
    get_vision,
    get_web,
    list_provider_configs,
    list_visible_models,
    project_config_path,
    remove_always_allowed_tool,
    remove_command_rule,
    remove_key,
    remove_profile,
    remove_provider,
    reset_default_mode,
    reset_sampling,
    resolve_model,
    save_profile,
    search_model_catalog,
    set_active_providers,
    set_acp,
    set_budget,
    set_browser,
    set_default_mode,
    set_key,
    set_lsp,
    set_media,
    set_media_model,
    set_model_filter,
    set_network,
    set_output_style,
    set_prompt_cache,
    set_remote,
    set_sampling,
    set_sandbox,
    set_provider_model,
    set_selected_provider,
    set_shell_config,
    set_subagents,
    set_system_prompt,
    set_team,
    set_telemetry,
    set_trusted_workspace,
    set_ui,
    set_update,
    set_verify_command,
    set_vision,
    set_web,
    update_provider,
)
from kiwimatecoder.i18n import LOCALES, t
from kiwimatecoder.permissions import PermissionMode
from kiwimatecoder.providers import DEFAULT_PROVIDER_ID, REGISTRY, ProviderConfig
from kiwimatecoder.session import (
    Session,
    apply_session_profile,
    export_session_markdown,
    fork_session,
    list_saved_sessions,
    load_session,
    save_session,
)
from kiwimatecoder.templates import discover_templates
from kiwimatecoder import ui
from kiwimatecoder.ui import (
    COLOR_MODES,
    KEYBINDINGS,
    NOTIFY_MODES,
    OUTPUT_MODES,
    SPINNER_MODES,
    THEMES,
    glyph,
)
from kiwimatecoder.tools.paths import (
    PathError,
    display_path,
    resolve_for_read,
    resolve_in_workspace,
    workspace_ref,
)

if TYPE_CHECKING:
    from kiwimatecoder.lsp import LspManager
    from kiwimatecoder.mcp import McpManager


class CommandResult:
    """Sentinel results a command can return."""

    CONTINUE: str = "continue"
    EXIT: str = "exit"


@dataclass(frozen=True)
class CommandOption:
    """One value offered by an interactive slash-command selector.

    Options that share a ``group`` title are drawn together in their own box
    above the ungrouped ones (experimental providers use this).
    """

    value: str
    label: str
    group: str | None = None


@dataclass(frozen=True)
class SelectionPrompt:
    """Terminal-agnostic description of an interactive selection prompt."""

    title: str
    text: str
    options: tuple[CommandOption, ...]
    selected: str | None = None
    empty_message: str = "No choices are available."


@dataclass(frozen=True)
class MultiSelectionPrompt:
    """Terminal-agnostic description of an interactive checklist prompt."""

    title: str
    text: str
    options: tuple[CommandOption, ...]
    selected: tuple[str, ...] = ()
    empty_message: str = "No choices are available."


CommandSelector = Callable[[SelectionPrompt], str | None]
CommandMultiSelector = Callable[[MultiSelectionPrompt], list[str] | None]


# The spellings /config accepts for "set an API key": /config <section> <action>
# <provider> <key>. Shared by the parser and by line_carries_secret so the two
# cannot drift apart.
CONFIG_KEY_SECTIONS = frozenset({"keys", "key", "api-key", "api-keys"})
CONFIG_KEY_SET_ACTIONS = frozenset({"set", "save", "add"})


def split_args(text: str, *, windows: bool | None = None) -> list[str]:
    """Split a typed slash-command argument the way ``shlex.split`` does.

    On Windows a backslash is the path separator, not an escape: POSIX
    ``shlex.split`` turns ``C:\\Users\\me\\ca.pem`` into ``C:Usersmeca.pem``. There
    the backslash is kept literally, so quoting is the only way to keep a space, a
    quote or ``#`` in one argument. Both ``"..."`` and ``'...'`` still quote, so the
    single-quoted output of ``shlex.quote``/``shlex.join`` (the /config menu runs its
    commands through ``shlex.join``) reads back unchanged. Everywhere else this is
    exactly ``shlex.split``. ``windows`` overrides the platform test (for tests).
    Raises ``ValueError`` for an unterminated quote, as ``shlex.split`` does.
    """
    lex = shlex.shlex(text, posix=True)
    lex.whitespace_split = True
    lex.commenters = ""
    if (os.name == "nt") if windows is None else windows:
        lex.escape = ""
    return list(lex)


def line_carries_secret(line: str) -> bool:
    """Whether a typed line is a ``/config key set <provider> <key>`` command.

    Such a line contains an API key, so it must not be written to the history
    file. Matches how ``dispatch`` reads it: any spacing after the slash, any
    letter case, quotes honoured.
    """
    text = line.strip()
    if not text.startswith("/"):
        return False
    try:
        parts = split_args(text[1:])
    except ValueError:  # an unterminated quote: be conservative, not exact
        parts = text[1:].split()
    return (
        len(parts) >= 3
        and parts[0].lower() == "config"
        and parts[1].lower() in CONFIG_KEY_SECTIONS
        and parts[2].lower() in CONFIG_KEY_SET_ACTIONS
    )


def dispatch(
    line: str,
    session: Session,
    console: Console,
    selector: CommandSelector | None = None,
    prompt_input: Callable[[str], str] | None = None,
    multi_selector: CommandMultiSelector | None = None,
    secret_input: Callable[[str], str] | None = None,
) -> str:
    """Run a slash command. Returns CommandResult.CONTINUE or .EXIT.

    ``prompt_input`` reads an ordinary typed answer; ``secret_input`` reads one
    that must not be echoed (an API key). Either may be omitted.
    """
    parts = line[1:].strip().split(maxsplit=1)
    name = parts[0].lower() if parts else ""
    arg = parts[1].strip() if len(parts) > 1 else ""

    handler = _COMMANDS.get(name)
    if handler is None:
        console.print(f"[yellow]{escape(str(t('error.unknown_command', name=name)))}[/yellow]")
        return CommandResult.CONTINUE

    if name == "config" and not arg and selector is not None:
        return _config_interact(
            session, console, selector, prompt_input, multi_selector, secret_input
        )

    if name == "provider" and not arg and multi_selector is not None:
        checklist = _multi_selection_prompt(session)
        if checklist is not None:
            if not checklist.options:
                console.print(f"[yellow]{escape(checklist.empty_message)}[/yellow]")
                return CommandResult.CONTINUE
            chosen = multi_selector(checklist)
            if chosen is None:
                return CommandResult.CONTINUE
            valid = {option.value for option in checklist.options}
            if not chosen or any(pid not in valid for pid in chosen):
                console.print("[red]The selector returned an invalid choice.[/red]")
                return CommandResult.CONTINUE
            _apply_provider_checklist(session, console, chosen, selector)
            return CommandResult.CONTINUE

    if not arg and selector is not None:
        prompt = _selection_prompt(name, session, console)
        if prompt is not None:
            if not prompt.options:
                console.print(f"[yellow]{escape(prompt.empty_message)}[/yellow]")
                return CommandResult.CONTINUE
            selected = selector(prompt)
            if selected is None:
                return CommandResult.CONTINUE
            if selected not in {option.value for option in prompt.options}:
                console.print("[red]The selector returned an invalid choice.[/red]")
                return CommandResult.CONTINUE
            arg = selected
    if name == "model":
        # /model search <term> needs the selector to offer a filtered picker.
        return _model(arg, session, console, selector)
    if name == "provider":
        # Switching to a provider with no chosen model asks for one.
        return _provider(arg, session, console, selector)
    selector_handler = _SELECTOR_COMMANDS.get(name)
    if selector_handler is not None:
        # /image and /video open a model picker when no model is chosen.
        return selector_handler(arg, session, console, selector)
    return handler(arg, session, console)


def _help(arg: str, session: Session, console: Console) -> str:
    for group, entries in _HELP_GROUPS:
        table = Table(title=t(group), show_header=True, expand=False)
        table.add_column("Command", style="cyan", no_wrap=True)
        table.add_column("Description")
        for cmd, desc in entries:
            # Escaped: rich reads argument hints like [name|refresh] as markup
            # tags and would drop them from the table.
            table.add_row(escape(cmd), desc)
        console.print(table)
    _print_custom_commands(session, console)
    console.print("[dim]" + t("help.tip") + "[/dim]")
    return CommandResult.CONTINUE


def _print_custom_commands(session: Session, console: Console) -> None:
    """Append the discovered prompt templates as a help group."""
    templates = discover_templates(session.workspace_root)
    if not templates:
        return
    table = Table(title=t("help.group.custom"), show_header=True, expand=False)
    table.add_column("Command", style="cyan", no_wrap=True)
    table.add_column("Description")
    for name, template in templates.items():
        table.add_row(escape(f"/{name}"), escape(template.description))
    console.print(table)


def _templates(arg: str, session: Session, console: Console) -> str:
    templates = discover_templates(session.workspace_root)
    if not templates:
        console.print(
            "[dim]No custom command templates. Add .md files to "
            ".kiwimatecoder/commands/ or ~/.kiwimatecoder/commands/.[/dim]"
        )
        return CommandResult.CONTINUE
    table = Table(title="Custom command templates", show_header=True)
    table.add_column("Command", style="cyan", no_wrap=True)
    table.add_column("Description")
    table.add_column("Path", style="dim", overflow="fold")
    for name, template in templates.items():
        table.add_row(
            escape(f"/{name}"),
            escape(template.description),
            escape(str(template.path)),
        )
    console.print(table)
    return CommandResult.CONTINUE


def _exit(arg: str, session: Session, console: Console) -> str:
    console.print("[dim]Goodbye![/dim]")
    return CommandResult.EXIT


def _clear(arg: str, session: Session, console: Console) -> str:
    session.reset_history()
    console.print("[dim]Conversation cleared.[/dim]")
    return CommandResult.CONTINUE


_MODEL_REFRESH_WORDS = {"refresh", "--refresh", "-r", "update"}
_MODEL_LIST_WORDS = {"list", "--list", "ls"}
_MODEL_SEARCH_WORDS = {"search", "find", "--search"}


def _format_age(seconds: float) -> str:
    """Render a cache age as a short human string."""
    if seconds < 90:
        return "just now"
    minutes = seconds / 60
    if minutes < 90:
        return f"{int(minutes)}m ago"
    hours = minutes / 60
    if hours < 48:
        return f"{int(hours)}h ago"
    return f"{int(hours / 24)}d ago"


def _catalog_status(catalog: ModelCatalog) -> str:
    """Describe where a catalog came from, for display."""
    if catalog.source == "curated":
        return "built-in list"
    age = (
        _format_age(max(0.0, time.time() - catalog.fetched_at))
        if catalog.fetched_at
        else "unknown age"
    )
    return f"live from provider, {'refreshed' if catalog.source == 'live' else 'cached'} {age}"


def _report_catalog(
    catalog: ModelCatalog,
    provider: ProviderConfig,
    current: str,
    console: Console,
    *,
    verbose: bool,
    command: str = "/model",
    kind: str = "chat",
) -> None:
    """Print what a catalog refresh changed.

    Kept quiet on the selector path (``verbose=False``) — only real news is
    worth interrupting a model pick: models that appeared, models the provider
    retired, and a current model that no longer exists. Media listings are
    filtered by name/modality, so a typed media id they do not list may still
    exist; for those kinds only a model the refresh actually removed is news.
    """
    if catalog.source == "live":
        if verbose:
            console.print(
                f"[green]Refreshed {escape(provider.name)} models[/green] — "
                f"{len(catalog.models)} offered."
            )
        if catalog.added:
            console.print(
                f"[green]New ({len(catalog.added)}):[/green] "
                f"{escape(summarize_ids(catalog.added))}"
            )
        if catalog.removed:
            console.print(
                f"[yellow]Deprecated, removed ({len(catalog.removed)}):[/yellow] "
                f"{escape(summarize_ids(catalog.removed))}"
            )
        if verbose and not catalog.added and not catalog.removed:
            console.print("[dim]No changes since the last check.[/dim]")
        gone = (
            current not in catalog.models
            if kind == "chat"
            else current in catalog.removed
        )
        if current and gone:
            console.print(
                f"[yellow]Current model[/yellow] [cyan]{escape(current)}[/cyan] "
                f"[yellow]is no longer offered by {escape(provider.name)}.[/yellow] "
                f"Pick another with {command}."
            )
        return

    if catalog.error:
        console.print(
            f"[dim]Could not refresh models ({escape(str(catalog.error))}); "
            f"using the {'cached' if catalog.source == 'cache' else 'built-in'} "
            "list.[/dim]"
        )
    elif verbose:
        console.print(f"[dim]Using the {_catalog_status(catalog)}.[/dim]")


def _provider_catalog(
    provider: ProviderConfig,
    current: str,
    console: Console,
    *,
    force: bool = False,
    verbose: bool = False,
    kind: str = "chat",
) -> ModelCatalog:
    """Resolve ``provider``'s catalog (``current`` pinned first) and report changes."""
    noun = "models" if kind == "chat" else f"{kind} models"
    with console.status(f"Checking {escape(provider.name)} for new {noun}…"):
        catalog = get_model_catalog(
            provider.id, refresh=True, force=force, keep=(current,), kind=kind
        )
    command = "/model" if kind == "chat" else f"/{kind} model"
    _report_catalog(
        catalog, provider, current, console, verbose=verbose, command=command, kind=kind
    )
    return catalog


def _model_catalog_for(
    session: Session, console: Console, *, force: bool = False, verbose: bool = False
) -> ModelCatalog:
    """Resolve the catalog for the active provider and report what changed."""
    return _provider_catalog(
        session.provider, session.model, console, force=force, verbose=verbose
    )


def model_selection_prompt(
    provider: ProviderConfig,
    current: str = "",
    console: Console | None = None,
    *,
    force: bool = False,
    title: str | None = None,
    kind: str = "chat",
) -> SelectionPrompt:
    """Offer ``provider``'s models, refreshing its catalog first.

    Session-free so the setup wizard and ``/provider`` can ask for a model for
    a provider that is not (yet) the session's primary. ``force`` refetches the
    live listing even when the cache is fresh (e.g. right after a key is set).
    ``kind`` picks the chat catalog (default) or an ``image`` / ``video`` one.
    """
    quiet = console or Console(quiet=True)
    catalog = _provider_catalog(provider, current, quiet, force=force, kind=kind)
    models = apply_model_filter(provider.id, catalog.models, kind=kind)
    noun = "model" if kind == "chat" else f"{kind} model"
    empty = (
        f"No models are visible for {provider.id}. "
        "Use /config models clear or /model <name>."
        if kind == "chat"
        else f"No {kind} models are listed for {provider.id}. "
        f"Type one by name with /{kind} model <id>."
    )
    return SelectionPrompt(
        title=title or f"Choose a {noun} for {provider.name}",
        text=(
            f"Choose a {noun} from {provider.name} "
            f"({provider.id}) — {_catalog_status(catalog)}."
            f"\nCurrent {noun}: {current or '(none chosen)'}"
        ),
        options=tuple(CommandOption(model, model) for model in models),
        selected=current if current in models else None,
        empty_message=empty,
    )


def _warn_if_no_model(session: Session, console: Console) -> None:
    """Point at /model when the session's provider has no chosen model."""
    if not session.model:
        console.print(
            f"[yellow]No model chosen for {escape(session.provider.name)} — choose "
            "one with /model.[/yellow]"
        )


def _model_hint(provider: ProviderConfig, session: Session) -> str:
    """The command that chooses a model for ``provider`` in this session."""
    if provider.id == session.provider_id:
        return "/model"
    return f"/config model set <model> {provider.id}"


def _choose_provider_model(
    provider: ProviderConfig,
    session: Session,
    console: Console,
    selector: CommandSelector | None,
) -> str:
    """Ask for (and persist) a model for ``provider``; return it, or "".

    There are no default models, so adding a provider is when its model is
    chosen. Without an interactive selector, say how to choose one instead.
    """
    if selector is not None:
        prompt = model_selection_prompt(provider, "", console)
        chosen = _run_selector(selector, prompt) if prompt.options else None
        if chosen:
            set_provider_model(provider.id, chosen)
            return chosen
    console.print(
        f"[yellow]No model chosen for {escape(provider.name)} — choose one with "
        f"{escape(_model_hint(provider, session))}.[/yellow]"
    )
    return ""


def _print_model_catalog(session: Session, console: Console, catalog: ModelCatalog) -> None:
    visible = apply_model_filter(session.provider_id, catalog.models)
    table = Table(
        title=escape(f"{session.provider.name} models ({_catalog_status(catalog)})"),
        show_header=True,
    )
    table.add_column("model", style="cyan")
    table.add_column("")
    for model in visible:
        table.add_row(escape(model), "active" if model == session.model else "")
    console.print(table)
    if not visible:
        console.print(
            f"[yellow]{escape(t('error.no_models', provider=session.provider_id))}[/yellow] "
            "Use /config models clear or /model <name>."
        )


def _print_model_search(
    session: Session, console: Console, models: Sequence[str], query: str
) -> None:
    table = Table(
        title=escape(
            f"{len(models)} match(es) for '{query}' "
            f"({_catalog_status(get_model_catalog(session.provider_id))})"
        ),
        show_header=True,
    )
    table.add_column("model", style="cyan")
    table.add_column("")
    for model in models:
        table.add_row(escape(model), "active" if model == session.model else "")
    console.print(table)


def _model_search(
    session: Session,
    console: Console,
    query: str,
    selector: CommandSelector | None,
) -> None:
    """Search the full catalog and offer the matches for selection."""
    with console.status(
        f"Searching {escape(session.provider.name)} models for '{escape(query)}'…"
    ):
        matches = search_model_catalog(
            session.provider_id, query, refresh=True, keep=(session.model,)
        )
    if not matches:
        console.print(
            "[yellow]"
            + escape(
                t(
                    "error.no_model_matches",
                    query=query,
                    provider=session.provider.name,
                    provider_id=session.provider_id,
                )
            )
            + "[/yellow]"
        )
        return

    if selector is not None:
        prompt = SelectionPrompt(
            title=f"Search: {query}",
            text=(
                f"{len(matches)} match(es) from {session.provider.name} "
                f"({session.provider_id}).\nCurrent model: {session.model}"
            ),
            options=tuple(CommandOption(model, model) for model in matches),
            selected=session.model if session.model in matches else None,
        )
        selected = _run_selector(selector, prompt)
        if selected is None:
            return
        _apply_model(session, selected, console)
        return

    _print_model_search(session, console, matches, query)


def _model(arg: str, session: Session, console: Console, selector: CommandSelector | None = None) -> str:
    if not arg:
        console.print(f"Current model: [cyan]{escape(session.model or '(none chosen)')}[/cyan]")
        return CommandResult.CONTINUE

    parts = arg.strip().split(maxsplit=1)
    action = parts[0].lower()
    rest = parts[1].strip() if len(parts) > 1 else ""
    if action in _MODEL_REFRESH_WORDS:
        catalog = _model_catalog_for(session, console, force=True, verbose=True)
        _print_model_catalog(session, console, catalog)
        return CommandResult.CONTINUE
    if action in _MODEL_LIST_WORDS:
        catalog = _model_catalog_for(session, console)
        _print_model_catalog(session, console, catalog)
        return CommandResult.CONTINUE
    if action in _MODEL_SEARCH_WORDS:
        if not rest:
            console.print("[yellow]Usage: /model search <term>[/yellow]")
            return CommandResult.CONTINUE
        _model_search(session, console, rest, selector)
        return CommandResult.CONTINUE

    _apply_model(session, arg, console)
    return CommandResult.CONTINUE


def _apply_model(session: Session, model: str, console: Console) -> None:
    """Switch the session model and remember it as this provider's choice."""
    session.model = model
    try:
        set_provider_model(session.provider_id, model)
    except KeyError:
        pass  # a loaded session's provider may no longer exist in config
    console.print(f"Model set to [cyan]{escape(model)}[/cyan].")


def _provider(
    arg: str,
    session: Session,
    console: Console,
    selector: CommandSelector | None = None,
) -> str:
    if not arg:
        active = {p.id for p in session.active_providers}
        table = Table(title="Providers", show_header=True)
        table.add_column("id", style="cyan")
        table.add_column("name")
        table.add_column("model")
        for p in list_provider_configs():
            if p.id in active:
                marker = " (primary)" if p.id == session.provider_id else " (active)"
            else:
                marker = ""
            table.add_row(
                escape(p.id + marker),
                escape(_provider_display_name(p)),
                escape(_table_model(p)),
            )
        console.print(table)
        return CommandResult.CONTINUE
    try:
        provider = get_provider_config(arg)
    except KeyError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        return CommandResult.CONTINUE
    session.set_active_providers(set_active_providers([arg]))
    if not session.model:
        session.model = _choose_provider_model(provider, session, console, selector)
    console.print(
        f"Provider set to [cyan]{escape(session.provider_id)}[/cyan] "
        f"(model: [cyan]{escape(session.model or '(none chosen)')}[/cyan])."
    )
    return CommandResult.CONTINUE


def _apply_provider_checklist(
    session: Session,
    console: Console,
    provider_ids: list[str],
    selector: CommandSelector | None = None,
) -> None:
    """Persist and apply a checked list of active providers.

    Every checked provider without a chosen model is asked for one (when a
    selector is available), since there are no default models.
    """
    try:
        ids = set_active_providers(provider_ids)
    except (KeyError, ValueError) as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        return
    session.set_active_providers(ids)
    for provider_id in ids:
        if session.model_for(provider_id):
            continue
        chosen = _choose_provider_model(
            get_provider_config(provider_id), session, console, selector
        )
        if chosen and provider_id == session.provider_id:
            session.model = chosen
    primary = ids[0]
    fallbacks = ids[1:]
    summary = (
        f"Active providers: [cyan]{escape(', '.join(ids))}[/cyan] "
        f"(primary: [cyan]{escape(primary)}[/cyan], "
        f"model: [cyan]{escape(session.model or '(none chosen)')}[/cyan])."
    )
    if fallbacks:
        summary += f"\n[dim]Fallbacks in order: {escape(', '.join(fallbacks))}[/dim]"
    console.print(summary)


EXPERIMENTAL_GROUP = "Experimental"


def _provider_model_label(provider: ProviderConfig) -> str:
    """What to show for a provider's model: the one chosen for it, if any."""
    chosen = get_provider_model(provider.id)
    if chosen:
        return chosen
    if provider.is_local:
        return "key required (local)" if provider.requires_key else "no key needed (local)"
    return "no model chosen"


def _provider_option(provider: ProviderConfig, role: str = "") -> CommandOption:
    """A provider picker option; experimental providers get their own box.

    The role and model come before the description so a narrow terminal
    truncates the least useful part.
    """
    details = [_provider_model_label(provider)]
    if provider.description:
        details.append(provider.description)
    return CommandOption(
        provider.id,
        f"{provider.name}{role} — {' · '.join(details)}",
        group=EXPERIMENTAL_GROUP if provider.experimental else None,
    )


def _provider_display_name(provider: ProviderConfig) -> str:
    """Provider name for tables, flagged when experimental."""
    return f"{provider.name} (experimental)" if provider.experimental else provider.name


def _table_model(provider: ProviderConfig) -> str:
    """The model column of provider tables."""
    return get_provider_model(provider.id) or ("(from server)" if provider.is_local else "—")


def _multi_selection_prompt(session: Session) -> MultiSelectionPrompt | None:
    """Build the checklist shown for a bare ``/provider``."""
    providers = list_provider_configs()
    by_id = {provider.id: provider for provider in providers}
    roster = [
        pid
        for pid in (session.active_provider_ids or [session.provider_id])
        if pid in by_id
    ]
    ordered = [by_id[pid] for pid in roster]
    seen = set(roster)
    ordered.extend(provider for provider in providers if provider.id not in seen)

    def _option(provider: ProviderConfig) -> CommandOption:
        if roster and provider.id == roster[0]:
            role = " (primary)"
        elif provider.id in roster:
            role = f" (fallback {roster.index(provider.id)})"
        else:
            role = ""
        return _provider_option(provider, role)

    return MultiSelectionPrompt(
        title="Select active providers",
        text=(
            "Check every provider you want on the failover roster. The first "
            "checked provider is the primary; later checks are fallbacks "
            "tried in that order if the primary fails. You choose a model for "
            "each newly added provider next."
        ),
        options=tuple(_option(provider) for provider in ordered),
        selected=tuple(roster),
    )


def _mode(arg: str, session: Session, console: Console) -> str:
    if not arg:
        console.print(f"Current mode: [cyan]{session.mode.value}[/cyan]")
        return CommandResult.CONTINUE
    try:
        session.mode = PermissionMode.from_str(arg)
    except ValueError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        return CommandResult.CONTINUE
    console.print(f"Mode set to [cyan]{session.mode.value}[/cyan].")
    return CommandResult.CONTINUE


_EFFORT_CLEAR_WORDS = frozenset({"default", "clear", "reset", "none", "unset"})
_EFFORT_USAGE = "Usage: /effort [minimal|low|medium|high|default] [--save]"


def _effort(arg: str, session: Session, console: Console) -> str:
    """Set the reasoning effort for this session, optionally saving the default."""
    words = arg.split()
    save = False
    tokens: list[str] = []
    for word in words:
        if word.lower() in {"--save", "save"}:
            save = True
        else:
            tokens.append(word)
    if len(tokens) > 1:
        console.print(f"[yellow]{escape(_EFFORT_USAGE)}[/yellow]")
        return CommandResult.CONTINUE
    value = tokens[0].strip().lower() if tokens else ""

    if not value:
        _print_effort(session, console)
        return CommandResult.CONTINUE

    if value in _EFFORT_CLEAR_WORDS:
        session.reasoning_effort = None
        if save:
            set_sampling({"reasoning_effort": None})
            console.print(
                "[green]Reasoning effort session override and saved default "
                "cleared; the provider's own default applies.[/green]"
            )
            return CommandResult.CONTINUE
        saved = get_sampling().get("reasoning_effort")
        if saved:
            console.print(
                "[green]Reasoning effort session override cleared.[/green] "
                f"The saved default ({escape(str(saved))}) applies."
            )
        else:
            console.print(
                "[green]Reasoning effort session override cleared.[/green] "
                "The provider's own default applies."
            )
        return CommandResult.CONTINUE

    try:
        effort = coerce_reasoning_effort(value)
    except ValueError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        console.print(f"[yellow]{escape(_EFFORT_USAGE)}[/yellow]")
        return CommandResult.CONTINUE
    session.reasoning_effort = effort
    if save:
        set_sampling({"reasoning_effort": effort})
        console.print(
            f"[green]Reasoning effort set to {escape(effort)} for this session "
            "and saved as the default.[/green]"
        )
    else:
        console.print(
            f"[green]Reasoning effort set to {escape(effort)} for this "
            "session.[/green] "
            f"[dim]`/effort {escape(effort)} --save` makes it the default.[/dim]"
        )
    return CommandResult.CONTINUE


def _print_effort(session: Session, console: Console) -> None:
    """Show the effective reasoning effort and where it comes from."""
    if session.reasoning_effort:
        console.print(
            "Reasoning effort: "
            f"[cyan]{escape(session.reasoning_effort)}[/cyan] (this session)"
        )
        return
    saved = get_sampling().get("reasoning_effort")
    if saved:
        console.print(
            f"Reasoning effort: [cyan]{escape(str(saved))}[/cyan] (saved default)"
        )
        return
    console.print("Reasoning effort: [cyan]provider default[/cyan]")


def _dry_run(arg: str, session: Session, console: Console) -> str:
    token = arg.strip().lower()
    if token in {"", "status", "show"}:
        state = "on" if session.dry_run else "off"
        console.print(f"Dry-run is [cyan]{state}[/cyan].")
        return CommandResult.CONTINUE
    if token in {"on", "true", "yes"}:
        session.dry_run = True
    elif token in {"off", "false", "no"}:
        session.dry_run = False
    elif token == "toggle":
        session.dry_run = not session.dry_run
    else:
        console.print("[yellow]Usage: /dry-run \\[on|off|toggle][/yellow]")
        return CommandResult.CONTINUE
    console.print(
        f"[green]Dry-run {'on' if session.dry_run else 'off'}.[/green]"
        + (
            " Mutating tools will show their preview without running."
            if session.dry_run
            else ""
        )
    )
    return CommandResult.CONTINUE


def _tools(arg: str, session: Session, console: Console) -> str:
    table = Table(title="Available Tools", show_header=True)
    table.add_column("Tool", style="cyan bold", no_wrap=True)
    table.add_column("Permission", no_wrap=True)
    table.add_column("Description")
    for tool in tools.TOOLS.values():
        if tool.needs_approval:
            perm = (
                "[green]always allowed[/green]"
                if session.is_always_allowed(tool.name)
                else "[yellow]needs approval[/yellow]"
            )
        else:
            perm = "[dim green]read-only[/dim green]"
        desc = tool.description.split(". ")[0] + "."
        table.add_row(escape(tool.name), perm, escape(desc))
    console.print(table)
    return CommandResult.CONTINUE


def _files(arg: str, session: Session, console: Console) -> str:
    if not session.touched_files:
        console.print("[dim]No files changed this session.[/dim]")
        return CommandResult.CONTINUE
    table = Table(title="Files Changed This Session", show_header=True)
    table.add_column("File Path", style="cyan")
    table.add_column("Status")
    table.add_column("Size", justify="right")
    for rel in session.touched_files:
        p = session.workspace_root / rel
        if p.exists() and p.is_file():
            size_bytes = p.stat().st_size
            size_str = (
                f"{size_bytes} B"
                if size_bytes < 1024
                else f"{size_bytes / 1024:.1f} KB"
            )
            status = "[green]exists[/green]"
        elif p.exists() and p.is_dir():
            size_str = "-"
            status = "[blue]directory[/blue]"
        else:
            size_str = "-"
            status = "[red]deleted/missing[/red]"
        table.add_row(escape(rel), status, size_str)
    console.print(table)
    return CommandResult.CONTINUE


def _looks_binary(path: Path) -> bool:
    try:
        with path.open("rb") as f:
            return b"\x00" in f.read(1024)
    except OSError:
        return False


def _context_ref(path: str, session: Session) -> str:
    resolved = resolve_in_workspace(path, session.workspace_root)
    return workspace_ref(resolved, session.workspace_root)


def _expand_context_input(
    raw_path: str, session: Session
) -> tuple[list[Path], list[str]]:
    if not has_magic(raw_path):
        try:
            return [resolve_in_workspace(raw_path, session.workspace_root)], []
        except PathError as exc:
            return [], [str(exc)]

    pattern = Path(raw_path)
    # A rooted or drive-qualified pattern ("/src/*.py" is not absolute on Windows)
    # cannot be matched under the workspace; Path.glob raises on it.
    if pattern.is_absolute() or pattern.root or pattern.drive:
        return [], [f"Glob patterns must be relative to the workspace: {raw_path}"]

    # Python 3.10-3.12 raise ValueError for "a**b", but 3.13 just returns no matches,
    # so the rule is checked here: '**' is a wildcard only as a whole path component.
    if any("**" in part and part != "**" for part in pattern.parts):
        return [], ["Invalid glob pattern: '**' can only be an entire path component"]

    root = session.workspace_root.resolve()
    errors: list[str] = []
    matches: list[Path] = []
    try:
        candidates = sorted(root.glob(raw_path))
    except (NotImplementedError, ValueError, OSError) as exc:
        return [], [f"Invalid glob pattern: {exc}"]
    for candidate in candidates:
        try:
            matches.append(resolve_in_workspace(str(candidate), session.workspace_root))
        except PathError as exc:
            errors.append(str(exc))
    if not matches and not errors:
        errors.append(f"No files matched: {raw_path}")
    return matches, errors


def _add_context(paths: list[str], session: Session, console: Console) -> None:
    if not paths:
        console.print("[yellow]Usage: /context add <path-or-glob> [...][/yellow]")
        return

    added = 0
    skipped = 0
    for raw_path in paths:
        matches, errors = _expand_context_input(raw_path, session)
        for error in errors:
            skipped += 1
            console.print(f"[yellow]Skipped {escape(str(raw_path))}: {escape(str(error))}[/yellow]")

        for resolved in matches:
            rel = workspace_ref(resolved, session.workspace_root)
            if not resolved.exists():
                skipped += 1
                console.print(f"[yellow]Skipped {escape(str(rel))}: file not found[/yellow]")
                continue
            if resolved.is_dir():
                skipped += 1
                console.print(f"[yellow]Skipped {escape(str(rel))}: is a directory[/yellow]")
                continue
            if _looks_binary(resolved):
                skipped += 1
                console.print(f"[yellow]Skipped {escape(str(rel))}: appears to be binary[/yellow]")
                continue
            if session.add_context_file(rel):
                added += 1
                console.print(f"[green]Added context:[/green] {escape(str(rel))}")
            else:
                skipped += 1
                console.print(f"[dim]Already in context:[/dim] {escape(str(rel))}")

    if added or skipped:
        console.print(
            f"[dim]Context files: {len(session.context_files)} "
            f"({added} added, {skipped} skipped).[/dim]"
        )


def _remove_context(paths: list[str], session: Session, console: Console) -> None:
    if not paths:
        console.print("[yellow]Usage: /context remove <path> [...][/yellow]")
        return

    removed = 0
    for raw_path in paths:
        try:
            rel = _context_ref(raw_path, session)
        except PathError as exc:
            console.print(f"[yellow]Skipped {escape(str(raw_path))}: {escape(str(exc))}[/yellow]")
            continue
        if session.remove_context_file(rel):
            removed += 1
            console.print(f"[green]Removed context:[/green] {escape(str(rel))}")
        else:
            console.print(f"[dim]Not in context:[/dim] {escape(str(rel))}")

    console.print(
        f"[dim]Context files: {len(session.context_files)} "
        f"({removed} removed).[/dim]"
    )


def _show_context(session: Session, console: Console) -> None:
    if not session.context_files:
        console.print("[dim]No pinned context files.[/dim]")
        return

    table = Table(title="Pinned context", show_header=True)
    table.add_column("path", style="cyan")
    table.add_column("status")
    for path in session.context_files:
        try:
            resolved = resolve_in_workspace(path, session.workspace_root)
        except PathError as exc:
            table.add_row(escape(str(path)), f"[red]{escape(str(exc))}[/red]")
            continue
        if not resolved.exists():
            table.add_row(escape(str(path)), "[yellow]missing[/yellow]")
        elif resolved.is_dir():
            table.add_row(escape(str(path)), "[yellow]directory[/yellow]")
        elif _looks_binary(resolved):
            table.add_row(escape(str(path)), "[yellow]binary[/yellow]")
        else:
            table.add_row(escape(str(path)), f"{resolved.stat().st_size} bytes")
    console.print(table)


def _context(arg: str, session: Session, console: Console) -> str:
    try:
        parts = split_args(arg)
    except ValueError as exc:
        console.print(f"[red]Could not parse command: {escape(str(exc))}[/red]")
        return CommandResult.CONTINUE

    if not parts or parts[0] in {"list", "ls"}:
        _show_context(session, console)
        return CommandResult.CONTINUE

    action = parts[0].lower()
    rest = parts[1:]
    if action in {"add", "pin"}:
        _add_context(rest, session, console)
    elif action in {"remove", "rm", "drop", "delete"}:
        _remove_context(rest, session, console)
    elif action == "clear":
        count = session.clear_context_files()
        console.print(f"[green]Cleared {count} context file(s).[/green]")
    else:
        _add_context(parts, session, console)
    return CommandResult.CONTINUE


def _mcp(arg: str, session: Session, console: Console) -> str:
    from kiwimatecoder import mcp

    parts = arg.strip().split(maxsplit=1)
    action = parts[0].lower() if parts and parts[0] else "list"
    manager = mcp.get_manager()
    if action in {"list", "ls", "status", "show"}:
        _mcp_show(manager, console)
        return CommandResult.CONTINUE
    if action in {"reload", "refresh"}:
        if manager is None:
            manager = mcp.McpManager(console=console)
            mcp.set_manager(manager)
        result = manager.reload()
        console.print(
            f"[green]MCP reloaded:[/green] {len(result.servers)} server(s) "
            f"connected, {len(result.tools)} tool(s) registered."
        )
        _mcp_show(manager, console)
        return CommandResult.CONTINUE
    console.print("[yellow]Usage: /mcp \\[list|reload][/yellow]")
    return CommandResult.CONTINUE


def _mcp_show(manager: "McpManager | None", console: Console) -> None:
    servers = get_mcp_servers()
    if not servers:
        console.print(
            "[dim]No MCP servers configured. Add one with "
            "`kiwimatecoder config mcp add <name> --command ...` or the "
            "mcp_servers config key.[/dim]"
        )
        return
    table = Table(title="MCP servers", show_header=True)
    table.add_column("server", style="cyan")
    table.add_column("transport")
    table.add_column("status")
    table.add_column("tools", justify="right")
    table.add_column("resources", justify="right")
    for name, spec in servers.items():
        transport = "stdio" if spec.get("command") else "http"
        failure = manager.failure_for(name) if manager is not None else None
        if spec.get("disabled"):
            status = "[dim]disabled[/dim]"
        elif manager is not None and manager.is_connected(name):
            status = "[green]connected[/green]"
        elif failure:
            status = f"[red]failed[/red] [dim]{escape(failure)}[/dim]"
        else:
            status = "[yellow]not connected[/yellow]"
        registered = manager.tools_for(name) if manager is not None else []
        resources = manager.resource_count(name) if manager is not None else None
        table.add_row(
            escape(name),
            transport,
            status,
            str(len(registered)) if manager is not None else "-",
            "-" if resources is None else str(resources),
        )
    console.print(table)

    tool_rows: list[tuple[str, str, str]] = []
    for server in servers:
        names = manager.tools_for(server) if manager is not None else []
        for tool_name in names:
            tool = tools.get_tool(tool_name)
            if tool is None:
                continue
            permission = (
                "[yellow]needs approval[/yellow]"
                if tool.needs_approval
                else "[dim green]read-only[/dim green]"
            )
            summary = tool.description.split(". ")[0] + "."
            tool_rows.append((tool_name, permission, escape(summary)))
    if tool_rows:
        tool_table = Table(title="MCP tools", show_header=True)
        tool_table.add_column("tool", style="cyan")
        tool_table.add_column("permission")
        tool_table.add_column("description")
        for row in tool_rows:
            tool_table.add_row(*row)
        console.print(tool_table)


def _lsp(arg: str, session: Session, console: Console) -> str:
    from kiwimatecoder import lsp

    parts = arg.strip().split(maxsplit=1)
    action = parts[0].lower() if parts and parts[0] else "status"
    manager = lsp.get_manager()
    if action in {"status", "show", "list", "ls"}:
        _lsp_show(manager, console)
        return CommandResult.CONTINUE
    if action in {"on", "enable", "enabled"}:
        settings = set_lsp(enabled=True)
        console.print(
            "[green]LSP on:[/green] servers start on first use "
            "(diagnostics after edits: "
            f"{'on' if settings['diagnostics_after_edits'] else 'off'})."
        )
        _lsp_show(manager, console)
        return CommandResult.CONTINUE
    if action in {"off", "disable", "disabled"}:
        set_lsp(enabled=False)
        if manager is not None:
            manager.shutdown()
        console.print("[green]LSP off.[/green] Running language servers stopped.")
        return CommandResult.CONTINUE
    if action in {"restart", "reload"}:
        if manager is None:
            console.print("[dim]No language servers have started yet.[/dim]")
            return CommandResult.CONTINUE
        manager.shutdown()
        console.print(
            "[green]LSP restarted:[/green] running servers stopped and "
            "failures cleared; they start again on first use."
        )
        return CommandResult.CONTINUE
    console.print("[yellow]Usage: /lsp \\[status|on|off|restart][/yellow]")
    return CommandResult.CONTINUE


def _lsp_show(manager: "LspManager | None", console: Console) -> None:
    from kiwimatecoder import lsp

    settings = get_lsp()
    state = "on" if settings["enabled"] else "off"
    console.print(
        f"LSP: [cyan]{state}[/cyan] "
        f"(timeout {settings['timeout']:g}s, diagnostics after edits "
        f"[cyan]{'on' if settings['diagnostics_after_edits'] else 'off'}[/cyan])"
    )
    servers = lsp.effective_servers()
    installed = lsp.available_servers()
    if installed:
        console.print(
            "Available servers: "
            + ", ".join(
                f"[cyan]{escape(name)}[/cyan] ({escape(str(spec.command))})"
                for name, spec in sorted(installed.items())
            )
        )
    else:
        console.print(
            "[dim]No language server commands found on PATH (install e.g. "
            "pyright-langserver, typescript-language-server, gopls, "
            "rust-analyzer, or clangd).[/dim]"
        )
    missing = sorted(set(servers) - set(installed))
    if missing:
        console.print(
            "[dim]Not installed: "
            + ", ".join(
                f"{escape(name)} ({escape(str(servers[name].command))})"
                for name in missing
            )
            + "[/dim]"
        )
    running = sorted(manager.clients) if manager is not None else []
    if running:
        console.print(
            "Running clients: "
            + ", ".join(f"[cyan]{escape(name)}[/cyan]" for name in running)
        )
    else:
        console.print("[dim]Running clients: none[/dim]")


def _config_help(console: Console) -> None:
    table = Table(title="/config commands", show_header=True)
    table.add_column("Command", style="cyan")
    table.add_column("Description")
    rows = [
        ("/config", "Show active providers, model, key, and model filter."),
        ("/config providers", "List built-in and custom providers."),
        (
            "/config provider add <id> <name> <base_url> <model> [key_env] "
            "[key_header=...] [key_prefix=...] [api_version=...]",
            "Add an OpenAI-compatible custom provider and the model to use with "
            "it. Quote names with spaces. Use key_header=api-key key_prefix= "
            "api_version=<date> for Azure.",
        ),
        ("/config provider remove <id>", "Remove a custom provider."),
        ("/config provider use <id>", "Persist and switch to a provider."),
        (
            "/config provider edit <id> name=... base_url=... model=... "
            "[key_env=...] [compat=...] [key_header=...] [key_prefix=...] "
            "[api_version=...]",
            "Update fields of a custom provider.",
        ),
        ("/config key set <provider> <key>", "Save an API key."),
        ("/config key remove <provider>", "Remove a stored API key."),
        ("/config key list", "Show which providers have keys configured."),
        (
            "/config model set <model> [provider]",
            "Choose the model for the active (or named) provider.",
        ),
        (
            "/config model reset [provider]",
            "Forget the model chosen for the active (or named) provider.",
        ),
        ("/config mode <set|reset>", "Set or reset the default permission mode."),
        (
            "/config models allow <model> [...]",
            "Only show these models for the active provider.",
        ),
        (
            "/config models deny <model> [...]",
            "Hide these models for the active provider.",
        ),
        ("/config models clear", "Clear model visibility for the active provider."),
        (
            "/config models refresh",
            "Fetch the provider's live model list, dropping deprecated ids.",
        ),
        (
            "/config permissions [list|remove <tool>|clear]",
            "Manage tools you approved with 'always'.",
        ),
        (
            "/config commands [list|allow <regex>|deny <regex>|"
            "remove <kind> <regex>|clear]",
            "Auto-approve or hard-block run_bash commands by regex.",
        ),
        (
            "/config trust [on|off]",
            "Allow or forbid read-only access outside the workspace root.",
        ),
        (
            "/config verify [set <command>|clear]",
            "Run a command automatically after successful file edits.",
        ),
        (
            "/config budget [show|tokens <n>|cost <usd>|clear]",
            "Set or clear session token/cost limits.",
        ),
        (
            "/config subagents [show|enable on|off|max-steps <n>]",
            "Configure the subagent task tool and its step limit.",
        ),
        (
            "/config browser [show|enable on|off|headless on|off|timeout <ms>]",
            "Configure optional Playwright browser automation.",
        ),
        (
            "/config shell [show|persistent on|off|timeout <s>|max-jobs <n>]",
            "Configure the persistent shell and background job cap.",
        ),
        (
            "/config sandbox [show|enable on|off|network on|off|"
            "add-path <path>|remove-path <path>|clear-paths]",
            "Sandbox shell commands with seatbelt (macOS) or bubblewrap (Linux).",
        ),
        (
            "/config remote [show|enable on|off|host <h>|user <u>|port <n>|"
            "identity <path>|workspace <path>|devcontainer <auto|off|name>]",
            "Run shell commands over SSH or in a devcontainer/Docker container.",
        ),
        (
            "/config acp [show|timeout <s>]",
            "Permission timeout for the ACP server used by editors.",
        ),
        (
            "/config sampling [show|set key=value ...|reset]",
            "Get or set temperature, top_p, max_tokens, reasoning_effort.",
        ),
        (
            "/config web [show|max-chars <n>|timeout <s>|allow-local <on|off>]",
            "Set web fetch/search limits and local-address access.",
        ),
        (
            "/config network [show|proxy <url|clear>|ca <path|clear>|"
            "offline <on|off>]",
            "Set the proxy, custom CA bundle, and offline mode.",
        ),
        (
            "/config vision [show|max-bytes <n>|max-images <n>]",
            "Set image attachment size and per-turn count limits.",
        ),
        (
            "/config media [show|<setting> <value>]",
            "Configure opt-in image and video generation (/image, /video, "
            "generate_image, generate_video). Settings: enable on|off, "
            "provider <id>, model <id|none> \\[provider], "
            "video-model <id|none> \\[provider], size <WxH>, duration <seconds>, "
            "video-size <WxH|720p|default>, output-dir <path>.",
        ),
        (
            "/config telemetry [show|enable on|off|level <lvl>|"
            "log-file <path>|max-bytes <n>]",
            "Configure opt-in local telemetry, debug logs, and crash reports.",
        ),
        (
            "/config style [set <default|concise|explanatory|code>]",
            "Show or set the output style.",
        ),
        (
            "/config prompt [set <text>|clear]",
            "Show, set, or clear a custom system-prompt addition.",
        ),
        (
            "/config profile [list|show <name>|save <name>|use <name>|remove <name>]",
            "Save or apply named configuration presets.",
        ),
        (
            "/config team [show|set-policy <path>|enforce on|off]",
            "Load a shared team policy overlay (global-only; no server).",
        ),
        (
            "/config ui [show|color <auto|always|never>|"
            "output <normal|compact|verbose>|ascii <on|off>|"
            "theme <default|ocean|magenta|mono>|locale <en|de|es>|"
            "keybindings <emacs|vim>|notify <off|bell|desktop>|notify-after <s>|"
            "spinner <auto|on|off>]",
            "Set theme, color, output verbosity, ASCII mode, locale, "
            "keybindings, notifications, and spinners.",
        ),
        (
            "/config cache [on|off]",
            "Cache the system prompt and tools on native Anthropic providers.",
        ),
        (
            "/config update [show|auto-check <on|off>|interval <hours>]",
            "Configure the periodic update check (auto_check, interval).",
        ),
        ("/doctor", "Run environment, config, and provider diagnostics."),
    ]
    for command, description in rows:
        table.add_row(escape(command), description)
    console.print(table)


def _config_show(session: Session, console: Console) -> None:
    provider = session.provider
    model_filter = get_model_filter(provider.id)
    active = [item.id for item in session.active_providers]
    active_line = ", ".join(
        f"[cyan]{escape(pid)}[/cyan]" + (" (primary)" if pid == active[0] else "")
        for pid in active
    )
    console.print(
        f"Active providers: {active_line}\n"
        f"Model: [cyan]{escape(session.model or '(none chosen)')}[/cyan]\n"
        f"Key: [cyan]{escape(describe_key(provider.id))}[/cyan] "
        f"({escape(provider.key_env)})\n"
        f"Model visibility: [cyan]{model_filter['mode']}[/cyan]"
    )
    if model_filter["models"]:
        console.print("Models: " + escape(", ".join(model_filter["models"])))
    sampling = get_sampling()
    sampling_line = (
        ", ".join(f"{key}={value}" for key, value in sampling.items())
        or "provider defaults"
    )
    if session.reasoning_effort:
        sampling_line += f" (session reasoning_effort={session.reasoning_effort})"
    console.print(
        f"Output style: [cyan]{escape(session.output_style)}[/cyan]\n"
        f"Sampling: [cyan]{escape(sampling_line)}[/cyan]\n"
        f"Custom system prompt: [cyan]{'set' if session.custom_system_prompt else 'none'}[/cyan]\n"
        "Always-allowed tools: [cyan]"
        f"{escape(', '.join(sorted(session.always_allowed)) or 'none')}[/cyan]\n"
        f"Trusted workspace: [cyan]{'on' if session.trusted_workspace else 'off'}[/cyan]"
    )
    ui_config = get_ui()
    console.print(
        f"UI: [cyan]{ui_config['theme']}[/cyan] theme, "
        f"[cyan]{ui_config['color']}[/cyan] color, "
        f"[cyan]{ui_config['output_mode']}[/cyan] output, "
        f"ascii [cyan]{'on' if ui_config['ascii'] else 'off'}[/cyan], "
        f"locale [cyan]{ui_config['locale']}[/cyan], "
        f"keys [cyan]{ui_config['keybindings']}[/cyan], "
        f"notify [cyan]{ui_config['notify']}[/cyan], "
        f"spinner [cyan]{ui_config['spinner']}[/cyan]"
    )
    network_config = get_network()
    console.print(
        "Network: proxy "
        f"[cyan]{escape(network_config['proxy'] or 'none')}[/cyan], "
        f"CA [cyan]{escape(network_config['ca_bundle'] or 'system')}[/cyan], "
        f"offline [cyan]{'on' if network_config['offline'] else 'off'}[/cyan]"
    )
    remote_config = get_remote()
    console.print(
        "Remote: "
        f"[cyan]{'on' if remote_config['enabled'] else 'off'}[/cyan] "
        f"(host [cyan]{escape(_remote_summary(remote_config))}[/cyan], "
        f"devcontainer [cyan]{escape(remote_config['devcontainer'])}[/cyan])"
    )
    console.print(_media_status_line(get_media()))
    console.print(_telemetry_status_line(get_telemetry()))
    project_path = project_config_path()
    if project_path is not None:
        console.print(
            f"Project config: [cyan]{escape(str(project_path))}[/cyan] (overrides global)"
        )
    command_rules = get_command_rules()
    if command_rules["allow"] or command_rules["deny"]:
        console.print(
            "Command rules: "
            + f"[cyan]{len(command_rules['deny'])} deny[/cyan], "
            + f"[cyan]{len(command_rules['allow'])} allow[/cyan]"
        )


def _config_providers(
    action_parts: list[str], session: Session, console: Console
) -> None:
    action = action_parts[0].lower() if action_parts else "list"
    rest = action_parts[1:]

    if action in {"list", "ls"}:
        table = Table(title="Providers", show_header=True)
        table.add_column("id", style="cyan")
        table.add_column("type")
        table.add_column("name")
        table.add_column("model")
        table.add_column("auth")
        table.add_column("base URL")
        active = {item.id for item in session.active_providers}
        for provider in list_provider_configs():
            if provider.id in active:
                marker = " (primary)" if provider.id == session.provider_id else " (active)"
            else:
                marker = ""
            if provider.is_local:
                kind = "local"
            elif provider.experimental:
                kind = "experimental"
            else:
                kind = "built-in" if provider.id in REGISTRY else "custom"
            auth = provider.key_header
            if provider.key_prefix:
                auth += f": {provider.key_prefix.strip()}"
            table.add_row(
                escape(provider.id + marker),
                kind,
                escape(provider.name),
                escape(_table_model(provider)),
                escape(auth),
                escape(provider.base_url),
            )
        console.print(table)
        return

    provider_add_fields = {"key_header", "key_prefix", "api_version"}

    if action in {"add", "create"}:
        if len(rest) < 4:
            console.print(
                "[yellow]Usage: /config provider add <id> <name> "
                "<base_url> <model> \\[key_env] \\[key_header=...] "
                "\\[key_prefix=...] \\[api_version=...][/yellow]"
            )
            return
        provider_id, name, base_url, model = rest[:4]
        extras = rest[4:]
        key_env: str | None = None
        if extras and "=" not in extras[0]:
            key_env = extras.pop(0)
        options: dict[str, str] = {}
        for pair in extras:
            if "=" not in pair:
                console.print(
                    f"[yellow]Expected field=value, got '{escape(pair)}'. "
                    "Known fields: key_header, key_prefix, api_version.[/yellow]"
                )
                return
            field, _, value = pair.partition("=")
            field = field.strip()
            if field not in provider_add_fields:
                console.print(
                    f"[yellow]Unknown provider field '{escape(field)}'. "
                    "Known fields: key_header, key_prefix, api_version.[/yellow]"
                )
                return
            options[field] = value
        try:
            provider = add_provider(
                provider_id,
                name,
                base_url,
                model,
                key_env,
                **options,
            )
        except ValueError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return
        console.print(
            f"[green]Added provider[/green] [cyan]{escape(provider.id)}[/cyan] "
            f"({escape(provider.name)}) with model [cyan]{escape(model)}[/cyan]."
        )
        return

    if action in {"remove", "rm", "delete"}:
        if not rest:
            console.print("[yellow]Usage: /config provider remove <id>[/yellow]")
            return
        provider_id = rest[0]
        roster = session.active_provider_ids or [session.provider_id]
        was_in_roster = provider_id in roster
        try:
            remove_provider(provider_id)
        except (KeyError, ValueError) as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return
        if was_in_roster:
            remaining = [pid for pid in roster if pid != provider_id]
            session.set_active_providers(remaining or [DEFAULT_PROVIDER_ID])
        console.print(
            f"[green]Removed provider[/green] [cyan]{escape(provider_id)}[/cyan]."
        )
        _warn_if_no_model(session, console)
        return

    if action in {"use", "select", "set"}:
        if not rest:
            console.print("[yellow]Usage: /config provider use <id>[/yellow]")
            return
        provider_id = rest[0]
        try:
            set_selected_provider(provider_id)
            session.set_active_providers([provider_id])
        except KeyError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return
        console.print(
            f"Provider set to [cyan]{escape(session.provider_id)}[/cyan] "
            f"(model: [cyan]{escape(session.model or '(none chosen)')}[/cyan])."
        )
        _warn_if_no_model(session, console)
        return

    if action in {"edit", "update"}:
        if len(rest) < 2:
            console.print(
                "[yellow]Usage: /config provider edit <id> name=... "
                "base_url=... model=... key_env=... compat=... "
                "key_header=... key_prefix=... api_version=...[/yellow]"
            )
            return
        provider_id = rest[0]
        known_fields = {
            "name",
            "base_url",
            "model",
            "default_model",  # older spelling of model=
            "key_env",
            "compat",
            "key_header",
            "key_prefix",
            "api_version",
        }
        kwargs: dict[str, str] = {}
        for pair in rest[1:]:
            if "=" not in pair:
                console.print(
                    f"[yellow]Expected field=value, got '{escape(pair)}'. "
                    "Known fields: name, base_url, model, key_env, "
                    "compat, key_header, key_prefix, api_version.[/yellow]"
                )
                return
            field, _, value = pair.partition("=")
            field = field.strip()
            if field not in known_fields:
                console.print(
                    f"[yellow]Unknown provider field '{escape(field)}'. "
                    "Known fields: name, base_url, model, key_env, "
                    "compat, key_header, key_prefix, api_version.[/yellow]"
                )
                return
            kwargs["model" if field == "default_model" else field] = value
        try:
            provider = update_provider(provider_id, **kwargs)
        except ValueError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return
        if "model" in kwargs:
            if provider.id == session.provider_id:
                session.model = kwargs["model"].strip()
            else:
                session.models.pop(provider.id, None)
        console.print(
            f"[green]Updated provider[/green] [cyan]{escape(provider.id)}[/cyan]."
        )
        return

    console.print("[yellow]Unknown provider config action. Try /config help.[/yellow]")


def _config_keys(
    action_parts: list[str],
    console: Console,
    selector: CommandSelector | None = None,
    prompt_input: Callable[[str], str] | None = None,
    secret_input: Callable[[str], str] | None = None,
) -> None:
    action = action_parts[0].lower() if action_parts else "list"
    rest = action_parts[1:]

    if action in {"list", "ls"}:
        table = Table(title="API keys", show_header=True)
        table.add_column("provider", style="cyan")
        table.add_column("env var")
        table.add_column("status")
        for provider in list_provider_configs():
            table.add_row(
                escape(provider.id),
                escape(provider.key_env),
                escape(describe_key(provider.id)),
            )
        console.print(table)
        console.print(
            "[dim]Change a key with /config key set <provider> <key> or from "
            "the /config menu.[/dim]"
        )
        return

    if action in CONFIG_KEY_SET_ACTIONS:
        if len(rest) < 2:
            if rest and selector is not None:
                _config_key_enter(rest[0], console, selector, prompt_input, secret_input)
                return
            console.print("[yellow]Usage: /config key set <provider> <key>[/yellow]")
            return
        provider_id, key = rest[0], rest[1]
        try:
            warning = set_key(provider_id, key)
        except KeyError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return
        console.print(
            f"[green]Saved API key for[/green] [cyan]{escape(provider_id)}[/cyan] — "
            f"now {escape(describe_key(provider_id))}."
        )
        if warning:
            console.print(f"[yellow]{escape(warning)}[/yellow]")
        return

    if action in {"remove", "rm", "delete", "clear"}:
        if not rest:
            console.print("[yellow]Usage: /config key remove <provider>[/yellow]")
            return
        provider_id = rest[0]
        try:
            existed = remove_key(provider_id)
        except KeyError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return
        if existed:
            console.print(
                f"[green]Removed stored API key for[/green] [cyan]{escape(provider_id)}[/cyan]."
            )
        else:
            console.print(f"[dim]No stored API key for {escape(provider_id)}.[/dim]")
        return

    if action in {"edit", "change"}:
        if not rest:
            console.print(
                "[yellow]Usage: /config key edit <provider>[/yellow]"
            )
            return
        if selector is None:
            console.print(
                "[yellow]Key editing needs the interactive menu. "
                "Run /config and pick Keys.[/yellow]"
            )
            return
        _config_key_enter(rest[0], console, selector, prompt_input, secret_input)
        return

    console.print("[yellow]Unknown key config action. Try /config help.[/yellow]")


def _config_key_enter(
    provider_id: str,
    console: Console,
    selector: CommandSelector,
    prompt_input: Callable[[str], str] | None,
    secret_input: Callable[[str], str] | None = None,
) -> None:
    """Interactive 'change this key' flow: set or remove, then a text entry.

    The key is read with ``secret_input`` so it is not echoed. Callers that only
    inject ``prompt_input`` (tests, embedders) keep working; with neither, the
    console's hidden-input prompt is used.
    """
    try:
        get_provider_config(provider_id)
    except KeyError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        return

    action_prompt = SelectionPrompt(
        title=f"Change key for {provider_id}",
        text=(
            f"Current key: {describe_key(provider_id)}.\n"
            "Set a new one, or remove the stored key."
        ),
        options=(
            CommandOption("set", "Enter a new API key"),
            CommandOption("remove", "Remove the stored API key"),
        ),
    )
    selected = _run_selector(selector, action_prompt)
    if selected is None:
        return

    if selected == "remove":
        existed = remove_key(provider_id)
        if existed:
            console.print(
                f"[green]Removed stored API key for[/green] [cyan]{escape(provider_id)}[/cyan]."
            )
        else:
            console.print(f"[dim]No stored API key for {escape(provider_id)}.[/dim]")
        return

    read_key = (
        secret_input
        or prompt_input
        or partial(console.input, password=ui.hide_typed_secrets())
    )
    console.print("[bold]Enter the new API key:[/bold]")
    try:
        new_key = read_key("key> ").strip()
    except (EOFError, KeyboardInterrupt):
        console.print("[yellow]Cancelled.[/yellow]")
        return
    if not new_key:
        console.print("[yellow]No key entered; nothing changed.[/yellow]")
        return
    warning = set_key(provider_id, new_key)
    console.print(
        f"[green]Saved API key for[/green] [cyan]{escape(provider_id)}[/cyan] — "
        f"now {escape(describe_key(provider_id))}."
    )
    if warning:
        console.print(f"[yellow]{escape(warning)}[/yellow]")


def _config_model(action_parts: list[str], session: Session, console: Console) -> None:
    action = action_parts[0].lower() if action_parts else "show"
    rest = action_parts[1:]

    if action == "show":
        console.print(f"Current model: [cyan]{escape(session.model or '(none chosen)')}[/cyan]")
        return
    if action == "set":
        if not rest:
            console.print("[yellow]Usage: /config model set <model> \\[provider][/yellow]")
            return
        model = rest[0]
        provider_id = rest[1] if len(rest) > 1 else session.provider_id
        try:
            provider = get_provider_config(provider_id)
            set_provider_model(provider_id, model)
        except KeyError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return
        if provider_id == session.provider_id:
            session.model = model
        else:
            # Drop any per-session override (e.g. from /load) so failover
            # uses the choice just saved.
            session.models.pop(provider_id, None)
        console.print(
            f"[green]Model for {escape(provider.name)} set to[/green] "
            f"[cyan]{escape(model)}[/cyan]."
        )
        return
    if action in {"reset", "clear"}:
        provider_id = rest[0] if rest else session.provider_id
        try:
            provider = get_provider_config(provider_id)
            set_provider_model(provider_id, None)
        except KeyError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return
        session.models.pop(provider_id, None)
        if provider_id != session.provider_id:
            console.print(f"[green]Model choice for {escape(provider.name)} cleared.[/green]")
            return
        session.model = resolve_model(provider)
        if session.model:
            console.print(
                f"[green]Model choice cleared.[/green] Using "
                f"[cyan]{escape(session.model)}[/cyan] from the "
                f"{escape(provider.name)} server."
            )
        else:
            console.print(
                f"[green]Model choice for {escape(provider.name)} cleared.[/green] "
                "Choose one with /model before chatting."
            )
        return
    console.print("[yellow]Unknown model config action. Try /config help.[/yellow]")


def _config_mode(action_parts: list[str], session: Session, console: Console) -> None:
    action = action_parts[0].lower() if action_parts else "show"
    rest = action_parts[1:]

    if action in {"show", "status"}:
        console.print(f"Default mode: [cyan]{escape(get_default_mode())}[/cyan]")
        return
    if action in {"set", "save"}:
        if not rest:
            console.print(
                "[yellow]Usage: /config mode set <ask|auto-accept|plan>[/yellow]"
            )
            return
        try:
            effective = set_default_mode(rest[0])
        except ValueError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return
        console.print(
            f"[green]Default mode set to[/green] [cyan]{effective}[/cyan]."
            f"[dim] (affects new sessions)[/dim]"
        )
        return
    if action in {"reset", "clear"}:
        effective = reset_default_mode()
        console.print(
            f"[green]Default mode reset to[/green] [cyan]{effective}[/cyan]."
        )
        return
    console.print("[yellow]Unknown mode config action. Try /config help.[/yellow]")


def _config_models(action_parts: list[str], session: Session, console: Console) -> None:
    action = action_parts[0].lower() if action_parts else "show"
    models = action_parts[1:]
    provider_id = session.provider_id

    if action in {"show", "list", "ls"}:
        model_filter = get_model_filter(provider_id)
        catalog = get_model_catalog(provider_id)
        visible = apply_model_filter(provider_id, catalog.models)
        console.print(
            f"Model visibility for [cyan]{escape(provider_id)}[/cyan]: "
            f"[cyan]{model_filter['mode']}[/cyan]\n"
            f"Catalog: [cyan]{_catalog_status(catalog)}[/cyan] "
            f"({len(catalog.models)} models)"
        )
        if model_filter["models"]:
            console.print("Configured list: " + escape(", ".join(model_filter["models"])))
        console.print(
            "Shown in completions: " + (escape(", ".join(visible)) or "\\[none]")
        )
        return

    if action in {"refresh", "update", "fetch"}:
        catalog = _model_catalog_for(session, console, force=True, verbose=True)
        _print_model_catalog(session, console, catalog)
        return

    if action in {"allow", "only"}:
        if not models:
            console.print("[yellow]Usage: /config models allow <model> [...][/yellow]")
            return
        try:
            set_model_filter(provider_id, "allow", models)
        except ValueError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return
        console.print(
            f"[green]Only showing these models for {escape(provider_id)}:[/green] "
            + escape(", ".join(models))
        )
        return

    if action in {"deny", "hide", "block"}:
        if not models:
            console.print("[yellow]Usage: /config models deny <model> [...][/yellow]")
            return
        try:
            set_model_filter(provider_id, "deny", models)
        except ValueError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return
        console.print(
            f"[green]Hiding these models for {escape(provider_id)}:[/green] "
            + escape(", ".join(models))
        )
        return

    if action in {"clear", "reset", "all"}:
        set_model_filter(provider_id, "all", [])
        console.print(f"[green]Cleared model visibility for {escape(provider_id)}.[/green]")
        return

    console.print("[yellow]Unknown models config action. Try /config help.[/yellow]")


def _config_permissions(
    action_parts: list[str], session: Session, console: Console
) -> None:
    action = action_parts[0].lower() if action_parts else "list"
    rest = action_parts[1:]

    if action in {"list", "ls", "show"}:
        allowed = sorted(session.always_allowed)
        if not allowed:
            console.print(
                "[dim]No persisted tool approvals. Answer 'always' at an "
                "approval prompt to add one.[/dim]"
            )
            return
        table = Table(title="Always-allowed tools", show_header=True)
        table.add_column("Tool", style="cyan")
        for name in allowed:
            table.add_row(escape(name))
        console.print(table)
        return

    if action in {"remove", "rm", "delete", "unallow"}:
        if not rest:
            console.print("[yellow]Usage: /config permissions remove <tool>[/yellow]")
            return
        name = rest[0]
        removed = remove_always_allowed_tool(name)
        session.always_allowed.discard(name)
        if removed:
            console.print(f"[green]Removed persisted approval for {escape(name)}.[/green]")
        else:
            console.print(f"[dim]No persisted approval for {escape(name)}.[/dim]")
        return

    if action in {"clear", "reset"}:
        count = clear_always_allowed_tools()
        session.always_allowed.clear()
        console.print(f"[green]Cleared {count} persisted tool approval(s).[/green]")
        return

    console.print(
        "[yellow]Usage: /config permissions \\[list|remove <tool>|clear][/yellow]"
    )


def _config_trust(action_parts: list[str], session: Session, console: Console) -> None:
    action = action_parts[0].lower() if action_parts else "show"

    if action in {"on", "true", "enable", "enabled"}:
        session.trusted_workspace = True
        set_trusted_workspace(True)
        console.print(
            "[yellow]Trusted workspace on:[/yellow] read-only tools may now "
            "read paths outside the workspace root. Writes stay sandboxed."
        )
        return

    if action in {"off", "false", "disable", "disabled"}:
        session.trusted_workspace = False
        set_trusted_workspace(False)
        console.print("[green]Trusted workspace off: reads are sandboxed.[/green]")
        return

    if action in {"show", "status", "list"}:
        state = "on" if session.trusted_workspace else "off"
        console.print(f"Trusted workspace: [cyan]{state}[/cyan]")
        return

    console.print("[yellow]Usage: /config trust \\[on|off][/yellow]")


def _config_verify(action_parts: list[str], session: Session, console: Console) -> None:
    action = action_parts[0].lower() if action_parts else "show"
    rest = action_parts[1:]

    if action in {"set", "update"}:
        command = " ".join(rest).strip()
        if not command:
            console.print("[yellow]Usage: /config verify set <command>[/yellow]")
            return
        set_verify_command(command)
        session.verify_command = command
        console.print(
            f"[green]Auto-verify command set:[/green] {escape(command)}\n"
            "[dim]Run after successful file edits, with output fed back to the model.[/dim]"
        )
        return

    if action in {"clear", "reset", "off", "none"}:
        set_verify_command("")
        session.verify_command = ""
        console.print("[green]Auto-verify disabled.[/green]")
        return

    if session.verify_command:
        console.print(f"Auto-verify: [cyan]{escape(session.verify_command)}[/cyan]")
    else:
        console.print("[dim]Auto-verify is off. Set it with /config verify set <command>.[/dim]")


def _config_budget(action_parts: list[str], session: Session, console: Console) -> None:
    action = action_parts[0].lower() if action_parts else "show"
    rest = action_parts[1:]

    def _limit(raw: str | None) -> str | None:
        if raw is None or raw.strip().lower() in {"clear", "none", "off", ""}:
            return None
        return raw.strip()

    if action in {"show", "list", "status"}:
        budget = get_budget()
        if not budget:
            console.print("[dim]No budget limits set.[/dim]")
            return
        console.print(
            "Budget: "
            + ", ".join(f"[cyan]{key}[/cyan]={value}" for key, value in budget.items())
        )
        return

    if action in {"tokens", "token"}:
        try:
            set_budget(max_tokens=_limit(rest[0] if rest else None))
        except ValueError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return
        budget = get_budget()
        console.print(
            "[green]Budget updated:[/green] "
            + (", ".join(f"{key}={value}" for key, value in budget.items()) or "none")
        )
        return

    if action in {"cost", "usd", "max-cost"}:
        try:
            set_budget(max_cost_usd=_limit(rest[0] if rest else None))
        except ValueError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return
        budget = get_budget()
        console.print(
            "[green]Budget updated:[/green] "
            + (", ".join(f"{key}={value}" for key, value in budget.items()) or "none")
        )
        return

    if action in {"clear", "reset"}:
        clear_budget()
        console.print("[green]Budget limits cleared.[/green]")
        return

    console.print(
        "[yellow]Usage: /config budget \\[show|tokens <n>|cost <usd>|clear][/yellow]"
    )


def _config_subagents(action_parts: list[str], console: Console) -> None:
    action = action_parts[0].lower() if action_parts else "show"
    rest = action_parts[1:]

    if action in {"show", "list", "status"}:
        settings = get_subagents()
        state = "on" if settings["enabled"] else "off"
        model = settings["model"] or "(session model)"
        console.print(
            f"Subagents: [cyan]{state}[/cyan] "
            f"(max steps {settings['max_steps']}, model {escape(model)})"
        )
        return

    if action in {"enable", "enabled", "on", "off"}:
        token = action if action in {"on", "off"} else (rest[0].lower() if rest else "")
        if token not in {"on", "off"}:
            console.print("[yellow]Usage: /config subagents enable <on|off>[/yellow]")
            return
        settings = set_subagents(enabled=token == "on")
        console.print(
            f"[green]Subagents {'on' if settings['enabled'] else 'off'}.[/green]"
        )
        return

    if action in {"max-steps", "steps"}:
        if not rest:
            console.print(
                f"Subagent max steps: [cyan]{get_subagents()['max_steps']}[/cyan]"
            )
            return
        try:
            settings = set_subagents(max_steps=rest[0])
        except ValueError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return
        console.print(f"[green]Subagent max steps:[/green] {settings['max_steps']}")
        return

    if action == "model":
        if not rest:
            current = get_subagents()["model"] or "(session model)"
            console.print(f"Subagent model: [cyan]{escape(current)}[/cyan]")
            return
        value = "" if rest[0].strip().lower() in {"clear", "none", "off"} else rest[0]
        settings = set_subagents(model=value)
        console.print(
            "[green]Subagent model:[/green] "
            f"{escape(settings['model'] or '(session model)')}"
        )
        return

    console.print(
        "[yellow]Usage: /config subagents "
        "\\[show|enable on|off|max-steps <n>][/yellow]"
    )


def _reset_browser_driver() -> None:
    """Drop the live Playwright page so the next call picks up new settings."""
    try:
        from kiwimatecoder import browser

        browser.reset_driver()
    except Exception:  # a stopped browser must never break config commands
        pass


def _config_browser(action_parts: list[str], console: Console) -> None:
    action = action_parts[0].lower() if action_parts else "show"
    rest = action_parts[1:]

    if action in {"show", "list", "ls", "status"}:
        settings = get_browser()
        console.print(
            f"Browser automation: "
            f"[cyan]{'on' if settings['enabled'] else 'off'}[/cyan]\n"
            f"Headless: [cyan]{'on' if settings['headless'] else 'off'}[/cyan]\n"
            f"Timeout: [cyan]{settings['timeout_ms']}ms[/cyan]"
        )
        return

    if action in {"enable", "enabled", "on", "off"}:
        token = action if action in {"on", "off"} else (rest[0].lower() if rest else "")
        if token not in {"on", "off"}:
            console.print("[yellow]Usage: /config browser enable <on|off>[/yellow]")
            return
        settings = set_browser(enabled=token == "on")
        _reset_browser_driver()
        console.print(
            f"[green]Browser automation "
            f"{'on' if settings['enabled'] else 'off'}.[/green]"
        )
        return

    if action == "headless":
        token = rest[0].lower() if rest else ""
        if token not in {"on", "off"}:
            console.print("[yellow]Usage: /config browser headless <on|off>[/yellow]")
            return
        settings = set_browser(headless=token == "on")
        _reset_browser_driver()
        console.print(
            f"[green]Browser headless:[/green] "
            f"{'on' if settings['headless'] else 'off'}"
        )
        return

    if action in {"timeout", "time-out"}:
        if not rest:
            console.print(
                f"Browser timeout: [cyan]{get_browser()['timeout_ms']}ms[/cyan]"
            )
            return
        try:
            settings = set_browser(timeout_ms=rest[0])
        except ValueError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return
        _reset_browser_driver()
        console.print(f"[green]Browser timeout:[/green] {settings['timeout_ms']}ms")
        return

    console.print(
        "[yellow]Usage: /config browser "
        "\\[show|enable on|off|headless on|off|timeout <ms>][/yellow]"
    )


def _config_shell(action_parts: list[str], console: Console) -> None:
    action = action_parts[0].lower() if action_parts else "show"
    rest = action_parts[1:]

    if action in {"show", "list", "ls", "status"}:
        settings = get_shell_config()
        console.print(
            f"Persistent shell: "
            f"[cyan]{'on' if settings['persistent'] else 'off'}[/cyan]\n"
            f"Command timeout: [cyan]{settings['timeout']}s[/cyan]\n"
            f"Background job cap: [cyan]{settings['max_jobs']}[/cyan]"
        )
        return

    if action in {"persistent", "enable", "enabled", "on", "off"}:
        token = (
            action
            if action in {"on", "off"}
            else (rest[0].lower() if rest else "")
        )
        if token not in {"on", "off"}:
            console.print("[yellow]Usage: /config shell persistent <on|off>[/yellow]")
            return
        settings = set_shell_config(persistent=token == "on")
        console.print(
            f"[green]Persistent shell "
            f"{'on' if settings['persistent'] else 'off'}.[/green]"
        )
        return

    if action in {"timeout", "time-out"}:
        if not rest:
            console.print(
                f"Shell command timeout: [cyan]{get_shell_config()['timeout']}s[/cyan]"
            )
            return
        try:
            settings = set_shell_config(timeout=rest[0])
        except ValueError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return
        console.print(f"[green]Shell timeout:[/green] {settings['timeout']}s")
        return

    if action in {"max-jobs", "jobs", "max"}:
        if not rest:
            console.print(
                "Background job cap: "
                f"[cyan]{get_shell_config()['max_jobs']}[/cyan]"
            )
            return
        try:
            settings = set_shell_config(max_jobs=rest[0])
        except ValueError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return
        console.print(f"[green]Background job cap:[/green] {settings['max_jobs']}")
        return

    console.print(
        "[yellow]Usage: /config shell "
        "\\[show|persistent on|off|timeout <s>|max-jobs <n>][/yellow]"
    )


def _config_sandbox(action_parts: list[str], console: Console) -> None:
    action = action_parts[0].lower() if action_parts else "show"
    rest = action_parts[1:]

    if action in {"show", "list", "ls", "status"}:
        settings = get_sandbox()
        writable = ", ".join(settings["extra_writable"]) or "(none)"
        console.print(
            f"Sandbox: [cyan]{'on' if settings['enabled'] else 'off'}[/cyan]\n"
            f"Network: [cyan]{'on' if settings['network'] else 'off'}[/cyan]\n"
            f"Extra writable paths: [cyan]{escape(writable)}[/cyan]"
        )
        return

    if action in {"enable", "enabled"}:
        token = rest[0].lower() if rest else ""
        if token not in {"on", "off"}:
            console.print("[yellow]Usage: /config sandbox enable <on|off>[/yellow]")
            return
        settings = set_sandbox(enabled=token == "on")
        console.print(
            f"[green]Sandbox {'on' if settings['enabled'] else 'off'}.[/green]"
        )
        return

    if action in {"network", "net"}:
        token = rest[0].lower() if rest else ""
        if token not in {"on", "off"}:
            console.print("[yellow]Usage: /config sandbox network <on|off>[/yellow]")
            return
        settings = set_sandbox(network=token == "on")
        console.print(
            f"[green]Sandbox network "
            f"{'on' if settings['network'] else 'off'}.[/green]"
        )
        return

    if action in {"add-path", "add"}:
        if not rest:
            console.print("[yellow]Usage: /config sandbox add-path <path>[/yellow]")
            return
        paths = list(get_sandbox()["extra_writable"])
        if rest[0] not in paths:
            paths.append(rest[0])
        try:
            set_sandbox(extra_writable=paths)
        except ValueError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return
        console.print(f"[green]Writable in sandbox:[/green] {escape(rest[0])}")
        return

    if action in {"remove-path", "remove"}:
        if not rest:
            console.print("[yellow]Usage: /config sandbox remove-path <path>[/yellow]")
            return
        current = get_sandbox()["extra_writable"]
        paths = [item for item in current if item != rest[0]]
        if len(paths) == len(current):
            console.print(f"[dim]No such writable path: {escape(rest[0])}[/dim]")
            return
        set_sandbox(extra_writable=paths)
        console.print(f"[green]Removed writable path:[/green] {escape(rest[0])}")
        return

    if action in {"clear-paths", "clear"}:
        set_sandbox(extra_writable=[])
        console.print("[green]Sandbox extra writable paths cleared.[/green]")
        return

    console.print(
        "[yellow]Usage: /config sandbox "
        "\\[show|enable on|off|network on|off|add-path <path>|"
        "remove-path <path>|clear-paths][/yellow]"
    )


def _remote_summary(settings: dict[str, Any]) -> str:
    host = str(settings.get("host") or "")
    if host:
        user = str(settings.get("user") or "")
        address = f"{user}@{host}" if user else host
        port = int(settings.get("port") or 22)
        if port != 22:
            address += f":{port}"
    else:
        address = "(none)"
    return address


def _config_remote(action_parts: list[str], console: Console) -> None:
    action = action_parts[0].lower() if action_parts else "show"
    rest = action_parts[1:]

    if action in {"show", "list", "ls", "status"}:
        settings = get_remote()
        console.print(
            f"Remote: [cyan]{'on' if settings['enabled'] else 'off'}[/cyan]\n"
            f"Host: [cyan]{escape(_remote_summary(settings))}[/cyan]\n"
            f"Identity: [cyan]{escape(settings['identity'] or '(default)')}[/cyan]\n"
            f"Workspace: [cyan]{escape(settings['workspace'] or '(remote default)')}[/cyan]\n"
            f"Devcontainer: [cyan]{escape(settings['devcontainer'])}[/cyan]"
        )
        return

    if action in {"enable", "enabled"}:
        token = rest[0].lower() if rest else ""
        if token not in {"on", "off"}:
            console.print("[yellow]Usage: /config remote enable <on|off>[/yellow]")
            return
        try:
            settings = set_remote(enabled=token == "on")
        except ValueError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return
        console.print(f"[green]Remote {'on' if settings['enabled'] else 'off'}.[/green]")
        return

    fields = {
        "host": "host",
        "user": "user",
        "port": "port",
        "identity": "identity",
        "workspace": "workspace",
        "devcontainer": "devcontainer",
    }
    field = fields.get(action)
    if field is not None:
        if not rest:
            current = get_remote()[field]
            shown = str(current) if current not in ("", None) else "(none)"
            console.print(f"Remote {field}: [cyan]{escape(shown)}[/cyan]")
            return
        try:
            updates: dict[str, Any] = {field: rest[0]}
            settings = set_remote(**updates)
        except ValueError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return
        updated = settings[field]
        shown = str(updated) if updated not in ("", None) else "(none)"
        console.print(f"[green]Remote {field}:[/green] [cyan]{escape(shown)}[/cyan]")
        return

    console.print(
        "[yellow]Usage: /config remote \\[show|enable on|off|host <host>|"
        "user <user>|port <n>|identity <path>|workspace <path>|"
        "devcontainer <auto|off|name>][/yellow]"
    )


def _config_acp(action_parts: list[str], console: Console) -> None:
    action = action_parts[0].lower() if action_parts else "show"
    rest = action_parts[1:]
    if action in {"show", "status"}:
        settings = get_acp()
        console.print(
            f"ACP permission timeout: [cyan]{settings['permission_timeout']}s[/cyan]"
        )
        return
    if action in {"timeout", "permission-timeout"}:
        if not rest:
            console.print("[yellow]Usage: /config acp timeout <seconds>[/yellow]")
            return
        try:
            settings = set_acp(permission_timeout=rest[0])
        except ValueError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return
        console.print(
            f"[green]ACP permission timeout: "
            f"{settings['permission_timeout']}s[/green]"
        )
        return
    console.print("[yellow]Usage: /config acp \\[show|timeout <s>][/yellow]")


def _config_commands(  # noqa: C901 - small parser, mirrors the other config sections
    action_parts: list[str], session: Session, console: Console
) -> None:
    action = action_parts[0].lower() if action_parts else "list"
    rest = action_parts[1:]

    if action in {"list", "ls", "show"}:
        rules = get_command_rules()
        session.command_rules = rules
        if not rules["allow"] and not rules["deny"]:
            console.print("[dim]No command rules set.[/dim]")
            return
        table = Table(title="Command rules (run_bash)", show_header=True)
        table.add_column("Kind", style="cyan")
        table.add_column("Pattern")
        for kind in ("deny", "allow"):
            for pattern in rules[kind]:
                table.add_row(kind, escape(pattern))
        console.print(table)
        return

    if action in {"allow", "deny"}:
        if not rest:
            console.print(
                f"[yellow]Usage: /config commands {action} <regex>[/yellow]"
            )
            return
        pattern = " ".join(rest)
        try:
            rules = add_command_rule(action, pattern)
        except ValueError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return
        session.command_rules = rules
        console.print(f"[green]Added {action} rule:[/green] {escape(pattern)}")
        return

    if action in {"remove", "rm", "delete"}:
        if len(rest) < 2:
            console.print(
                "[yellow]Usage: /config commands remove <allow|deny> <regex>[/yellow]"
            )
            return
        kind, pattern = rest[0].lower(), " ".join(rest[1:])
        try:
            existed = remove_command_rule(kind, pattern)
        except ValueError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return
        session.command_rules = get_command_rules()
        if existed:
            console.print(f"[green]Removed {kind} rule:[/green] {escape(pattern)}")
        else:
            console.print(f"[dim]No such {kind} rule: {escape(pattern)}[/dim]")
        return

    if action in {"clear", "reset"}:
        session.command_rules = clear_command_rules()
        console.print("[green]Cleared all command rules.[/green]")
        return

    console.print(
        "[yellow]Usage: /config commands \\[list|allow <regex>|deny <regex>|"
        "remove <allow|deny> <regex>|clear][/yellow]"
    )


def _config_sampling(
    action_parts: list[str], console: Console, session: Session | None = None
) -> None:
    action = action_parts[0].lower() if action_parts else "show"
    rest = action_parts[1:]

    if action in {"show", "list", "ls"}:
        sampling = get_sampling()
        if not sampling:
            if session is not None and session.reasoning_effort:
                console.print(
                    "[dim]Sampling: provider defaults (nothing saved). "
                    "Reasoning effort session override:[/dim] "
                    f"[cyan]{escape(session.reasoning_effort)}[/cyan]"
                )
                return
            console.print("[dim]Sampling: provider defaults (nothing set).[/dim]")
            return
        console.print(
            "Sampling: "
            + ", ".join(
                f"[cyan]{key}[/cyan]={escape(str(value))}"
                for key, value in sampling.items()
            )
        )
        if session is not None and session.reasoning_effort:
            console.print(
                "Reasoning effort session override: "
                f"[cyan]{escape(session.reasoning_effort)}[/cyan]"
            )
        return

    if action in {"set", "update"}:
        if not rest:
            console.print(
                "[yellow]Usage: /config sampling set temperature=0.2 top_p=0.9 "
                "max_tokens=4096 reasoning_effort=medium[/yellow]"
            )
            return
        updates: dict[str, str] = {}
        for item in rest:
            if "=" not in item:
                console.print(f"[red]Expected key=value, got '{escape(item)}'.[/red]")
                return
            key, value = item.split("=", 1)
            updates[key.strip()] = value.strip()
        try:
            effective = set_sampling(updates)
        except ValueError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return
        if session is not None and "reasoning_effort" in updates:
            # The saved default the user just typed wins over a session override.
            session.reasoning_effort = None
        console.print(
            "[green]Sampling set:[/green] "
            + ", ".join(f"{key}={escape(str(value))}" for key, value in effective.items())
        )
        return

    if action in {"reset", "clear"}:
        reset_sampling()
        if session is not None:
            session.reasoning_effort = None
        console.print("[green]Sampling reset to provider defaults.[/green]")
        return

    console.print(
        "[yellow]Usage: /config sampling \\[show|set key=value ...|reset][/yellow]"
    )


def _config_web(action_parts: list[str], console: Console) -> None:
    action = action_parts[0].lower() if action_parts else "show"
    rest = action_parts[1:]

    if action in {"show", "list", "ls", "status"}:
        settings = get_web()
        console.print(
            f"Web max chars: [cyan]{settings['max_chars']}[/cyan]\n"
            f"Web timeout: [cyan]{settings['timeout']:g}s[/cyan]\n"
            f"Allow local addresses: "
            f"[cyan]{'on' if settings['allow_local'] else 'off'}[/cyan]\n"
            f"Search provider: [cyan]{settings['search_provider']}[/cyan]"
        )
        return

    if action in {"max-chars", "max_chars", "chars"}:
        if not rest:
            console.print("[yellow]Usage: /config web max-chars <n>[/yellow]")
            return
        try:
            settings = set_web(max_chars=rest[0])
        except ValueError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return
        console.print(
            f"[green]Web max chars:[/green] {settings['max_chars']}"
        )
        return

    if action in {"timeout", "time-out"}:
        if not rest:
            console.print("[yellow]Usage: /config web timeout <seconds>[/yellow]")
            return
        try:
            settings = set_web(timeout=rest[0])
        except ValueError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return
        console.print(f"[green]Web timeout:[/green] {settings['timeout']:g}s")
        return

    if action in {"allow-local", "allow_local", "local"}:
        if not rest:
            console.print("[yellow]Usage: /config web allow-local <on|off>[/yellow]")
            return
        token = rest[0].strip().lower()
        if token not in {"on", "off", "true", "false", "yes", "no"}:
            console.print("[red]Expected 'on' or 'off'.[/red]")
            return
        enabled = token in {"on", "true", "yes"}
        settings = set_web(allow_local=enabled)
        console.print(
            f"[green]Allow local addresses:[/green] "
            f"{'on' if settings['allow_local'] else 'off'}"
        )
        return

    console.print(
        "[yellow]Usage: /config web \\[show|max-chars <n>|timeout <s>|"
        "allow-local <on|off>][/yellow]"
    )


_NETWORK_CLEAR_TOKENS = {"clear", "none", "off", "-", "default"}


def _config_network(action_parts: list[str], console: Console) -> None:
    action = action_parts[0].lower() if action_parts else "show"
    rest = action_parts[1:]

    if action in {"show", "list", "ls", "status"}:
        settings = get_network()
        console.print(
            f"Proxy: [cyan]{escape(settings['proxy'] or 'none')}[/cyan]\n"
            f"CA bundle: [cyan]{escape(settings['ca_bundle'] or 'system default')}[/cyan]\n"
            f"Offline mode: [cyan]{'on' if settings['offline'] else 'off'}[/cyan]"
        )
        return

    if action in {"proxy", "http-proxy"}:
        if not rest:
            console.print("[yellow]Usage: /config network proxy <url|clear>[/yellow]")
            return
        value = "" if rest[0].strip().lower() in _NETWORK_CLEAR_TOKENS else rest[0]
        try:
            settings = set_network(proxy=value)
        except ValueError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return
        console.print(f"[green]Proxy:[/green] {escape(settings['proxy'] or 'none')}")
        return

    if action in {"ca", "ca-bundle", "ca_bundle"}:
        if not rest:
            console.print(
                "[yellow]Usage: /config network ca <path|clear>[/yellow]"
            )
            return
        value = "" if rest[0].strip().lower() in _NETWORK_CLEAR_TOKENS else rest[0]
        try:
            settings = set_network(ca_bundle=value)
        except ValueError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return
        console.print(
            f"[green]CA bundle:[/green] "
            f"{escape(settings['ca_bundle'] or 'system default')}"
        )
        return

    if action in {"offline", "air-gap", "airgap"}:
        if not rest:
            current = "on" if get_network()["offline"] else "off"
            console.print(f"Offline mode: [cyan]{current}[/cyan]")
            return
        token = rest[0].strip().lower()
        if token in {"on", "true", "yes"}:
            set_network(offline=True)
            console.print(
                "[yellow]Offline mode on:[/yellow] cloud requests and web tools "
                "are blocked; local providers still work."
            )
        elif token in {"off", "false", "no"}:
            set_network(offline=False)
            console.print("[green]Offline mode off.[/green]")
        else:
            console.print("[red]Expected 'on' or 'off'.[/red]")
        return

    console.print(
        "[yellow]Usage: /config network \\[show|proxy <url|clear>|ca <path|clear>|"
        "offline <on|off>][/yellow]"
    )


def _config_vision(action_parts: list[str], console: Console) -> None:
    action = action_parts[0].lower() if action_parts else "show"
    rest = action_parts[1:]

    if action in {"show", "list", "ls", "status"}:
        settings = get_vision()
        console.print(
            f"Vision max image bytes: [cyan]{settings['max_image_bytes']:,}[/cyan]\n"
            f"Vision max images per turn: "
            f"[cyan]{settings['max_images_per_turn']}[/cyan]"
        )
        return

    if action in {"max-bytes", "max_bytes", "bytes"}:
        if not rest:
            console.print("[yellow]Usage: /config vision max-bytes <n>[/yellow]")
            return
        try:
            settings = set_vision(max_image_bytes=rest[0])
        except ValueError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return
        console.print(
            f"[green]Vision max image bytes:[/green] "
            f"{settings['max_image_bytes']:,}"
        )
        return

    if action in {"max-images", "max_images", "images"}:
        if not rest:
            console.print("[yellow]Usage: /config vision max-images <n>[/yellow]")
            return
        try:
            settings = set_vision(max_images_per_turn=rest[0])
        except ValueError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return
        console.print(
            f"[green]Vision max images per turn:[/green] "
            f"{settings['max_images_per_turn']}"
        )
        return

    console.print(
        "[yellow]Usage: /config vision \\[show|max-bytes <n>|max-images <n>][/yellow]"
    )


def _media_status_line(settings: dict[str, Any]) -> str:
    image_model = settings["model"] or "none chosen"
    video_model = settings["video_model"] or "none chosen"
    return (
        f"Media: [cyan]{'on' if settings['enabled'] else 'off'}[/cyan] "
        f"(provider [cyan]{escape(settings['provider'])}[/cyan], "
        f"image model [cyan]{escape(image_model)}[/cyan], "
        f"size [cyan]{settings['size']}[/cyan], "
        f"video model [cyan]{escape(video_model)}[/cyan], "
        f"video [cyan]{settings['video_duration']}s"
        f"{' ' + escape(settings['video_size']) if settings['video_size'] else ''}"
        f"[/cyan], "
        f"output [cyan]{escape(settings['output_dir'])}[/cyan])"
    )


_MEDIA_USAGE = (
    "Usage: /config media [show|enable on|off|model <id|none> [provider]|provider <id>|"
    "size <WxH>|video-model <id|none> [provider]|duration <seconds>|"
    "video-size <WxH|720p|default>|output-dir <path>]"
)


def _print_media_status(console: Console) -> None:
    """The media status line followed by each provider's chosen models."""
    settings = get_media()
    console.print(_media_status_line(settings))
    for line in media_module.format_models(settings):
        console.print(f"  [dim]{escape(line)}[/dim]")


def _config_media(action_parts: list[str], console: Console) -> None:
    action = action_parts[0].lower() if action_parts else "show"
    rest = action_parts[1:]

    if action in {"show", "list", "ls", "status"}:
        _print_media_status(console)
        return

    if action in {"enable", "on", "off", "disable"}:
        if action in {"on", "off", "disable"}:
            token = action
        elif rest:
            token = rest[0].lower()
        else:
            console.print("[yellow]Usage: /config media enable <on|off>[/yellow]")
            return
        if token in {"on", "true", "yes", "enable", "enabled"}:
            enabled = True
        elif token in {"off", "false", "no", "disable", "disabled"}:
            enabled = False
        else:
            console.print("[yellow]Usage: /config media enable <on|off>[/yellow]")
            return
        try:
            set_media(enabled=enabled)
        except ValueError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return
        console.print(
            f"[green]Media generation {'enabled' if enabled else 'disabled'}.[/green]"
        )
        if enabled:
            console.print(
                "[dim]`/image <prompt>` and `/video <prompt>` (and the "
                "generate_image / generate_video tools) are now available. "
                "Media API calls cost money; `/media` shows what is ready.[/dim]"
            )
            if not get_media()["model"]:
                console.print(
                    "[dim]For images, also choose a model: /image model[/dim]"
                )
            if not get_media()["video_model"]:
                console.print(
                    "[dim]For video, also choose a model: /video model[/dim]"
                )
        return

    if action in {"model", "video-model", "video_model"}:
        kind = "image" if action == "model" else "video"
        if not rest:
            usage = "model <id|none>" if kind == "image" else "video-model <id|none>"
            console.print(
                f"[yellow]Usage: /config media {usage} \\[provider][/yellow]"
            )
            return
        provider_id = get_media()["provider"]
        words = list(rest)
        if len(words) >= 2:
            try:
                get_provider_config(words[-1])
            except KeyError:
                pass  # not a provider id: the whole tail is the model id
            else:
                provider_id = words.pop()
        value = " ".join(words)
        cleared = value.lower() in _CLEAR_WORDS
        try:
            set_media_model(provider_id, kind, "" if cleared else value)
        except ValueError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return
        if cleared:
            console.print(
                f"[green]{kind.capitalize()} model for {escape(provider_id)} "
                "cleared.[/green]"
            )
        else:
            console.print(
                f"[green]{kind.capitalize()} model for {escape(provider_id)} set to "
                f"[/green][cyan]{escape(value)}[/cyan][green].[/green]"
            )
        _print_media_status(console)
        return

    hints = {
        "provider": "<id>",
        "size": "<WxH>",
        "duration": "<seconds>",
        "video-size": "<WxH|720p|default>",
        "output-dir": "<path>",
    }
    action = {"video_size": "video-size",
              "output_dir": "output-dir", "dir": "output-dir"}.get(action, action)
    if action in hints:
        if not rest:
            console.print(f"[yellow]Usage: /config media {action} {hints[action]}[/yellow]")
            return
        value = " ".join(rest)
        # ``none`` / ``default`` clear the optional video size.
        cleared = value.lower() in {"none", "default", "clear", "-"}
        try:
            if action == "provider":
                set_media(provider=rest[0])
            elif action == "size":
                set_media(size=rest[0])
            elif action == "duration":
                set_media(video_duration=rest[0])
            elif action == "video-size":
                set_media(video_size="" if cleared else rest[0])
            else:
                set_media(output_dir=value)
        except (ValueError, KeyError) as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return
        console.print(_media_status_line(get_media()))
        return

    console.print(f"[yellow]{escape(_MEDIA_USAGE)}[/yellow]")


def _telemetry_status_line(settings: dict[str, Any]) -> str:
    from kiwimatecoder import telemetry

    state = "on" if settings["enabled"] else "off"
    crashes = len(telemetry.crash_report_paths())
    return (
        f"Telemetry: [cyan]{state}[/cyan] "
        f"(level [cyan]{settings['level']}[/cyan], "
        f"log [cyan]{escape(str(telemetry.current_log_path()))}[/cyan], "
        f"{crashes} crash report(s))"
    )


def _config_telemetry(action_parts: list[str], console: Console) -> None:
    from kiwimatecoder import telemetry

    action = action_parts[0].lower() if action_parts else "show"
    rest = action_parts[1:]

    if action in {"show", "list", "ls", "status"}:
        settings = get_telemetry()
        console.print(_telemetry_status_line(settings))
        console.print(f"Max log bytes: [cyan]{settings['max_log_bytes']:,}[/cyan]")
        return

    if action in {"enable", "on", "off", "disable"}:
        if action in {"on", "off", "disable"}:
            token = action
        elif rest:
            token = rest[0].lower()
        else:
            console.print("[yellow]Usage: /config telemetry enable <on|off>[/yellow]")
            return
        if token in {"on", "true", "yes", "enable", "enabled"}:
            enabled = True
        elif token in {"off", "false", "no", "disable", "disabled"}:
            enabled = False
        else:
            console.print("[yellow]Usage: /config telemetry enable <on|off>[/yellow]")
            return
        try:
            set_telemetry(enabled=enabled)
        except ValueError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return
        telemetry.configure()
        settings = get_telemetry()
        console.print(
            f"[green]Telemetry {'enabled' if enabled else 'disabled'}.[/green]"
        )
        if enabled and settings["level"] == "off":
            console.print(
                "[dim]Set a level with /config telemetry level "
                "error|info|debug to start recording.[/dim]"
            )
        return

    if action in {"level", "log-file", "log_file", "max-bytes", "max_bytes"}:
        if not rest:
            console.print(
                "[yellow]Usage: /config telemetry "
                f"{action} <{'level' if action == 'level' else 'value'}>[/yellow]"
            )
            return
        try:
            if action == "level":
                set_telemetry(level=rest[0])
            elif action in {"log-file", "log_file"}:
                set_telemetry(log_file=" ".join(rest))
            else:
                set_telemetry(max_log_bytes=rest[0])
        except ValueError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return
        telemetry.configure()
        console.print(_telemetry_status_line(get_telemetry()))
        return

    console.print(
        "[yellow]Usage: /config telemetry "
        "\\[show|enable on|off|level <off|error|info|debug>|"
        "log-file <path>|max-bytes <n>][/yellow]"
    )


_UI_USAGE = (
    "/config ui [show|color <auto|always|never>|"
    "output <normal|compact|verbose>|ascii <on|off>|"
    "theme <default|ocean|magenta|mono>|locale <en|de|es>|"
    "keybindings <emacs|vim>|notify <off|bell|desktop>|notify-after <s>|"
    "spinner <auto|on|off>]"
)


def _config_ui(action_parts: list[str], console: Console) -> None:
    action = action_parts[0].lower() if action_parts else "show"
    rest = action_parts[1:]

    if action in {"show", "list", "status"}:
        current = get_ui()
        console.print(
            "UI: "
            f"theme=[cyan]{current['theme']}[/cyan], "
            f"color=[cyan]{current['color']}[/cyan], "
            f"output=[cyan]{current['output_mode']}[/cyan], "
            f"ascii=[cyan]{'on' if current['ascii'] else 'off'}[/cyan], "
            f"locale=[cyan]{current['locale']}[/cyan], "
            f"keybindings=[cyan]{current['keybindings']}[/cyan], "
            f"notify=[cyan]{current['notify']}[/cyan], "
            f"notify-after=[cyan]{current['notify_after_seconds']}s[/cyan], "
            f"spinner=[cyan]{current['spinner']}[/cyan]"
        )
        return

    if action in {
        "color",
        "output",
        "ascii",
        "theme",
        "locale",
        "keybindings",
        "notify",
        "notify-after",
        "spinner",
    }:
        if not rest:
            console.print(f"[yellow]Usage: /config ui {action} <value>[/yellow]")
            return
        value = rest[0]
        try:
            if action == "color":
                set_ui(color=value)
            elif action == "output":
                set_ui(output_mode=value)
            elif action == "theme":
                set_ui(theme=value)
            elif action == "locale":
                set_ui(locale=value)
                from kiwimatecoder.i18n import set_locale

                set_locale(value)
            elif action == "keybindings":
                set_ui(keybindings=value)
            elif action == "notify":
                set_ui(notify=value)
            elif action == "notify-after":
                set_ui(notify_after_seconds=value)
            elif action == "spinner":
                set_ui(spinner=value)
            else:
                token = value.strip().lower()
                if token in {"on", "true", "yes", "enable", "enabled"}:
                    set_ui(ascii=True)
                elif token in {"off", "false", "no", "disable", "disabled"}:
                    set_ui(ascii=False)
                else:
                    console.print("[yellow]Usage: /config ui ascii <on|off>[/yellow]")
                    return
        except ValueError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return
        current = get_ui()
        console.print(
            "[green]UI updated:[/green] "
            f"theme=[cyan]{current['theme']}[/cyan], "
            f"color=[cyan]{current['color']}[/cyan], "
            f"output=[cyan]{current['output_mode']}[/cyan], "
            f"ascii=[cyan]{'on' if current['ascii'] else 'off'}[/cyan], "
            f"locale=[cyan]{current['locale']}[/cyan], "
            f"keybindings=[cyan]{current['keybindings']}[/cyan], "
            f"notify=[cyan]{current['notify']}[/cyan], "
            f"notify-after=[cyan]{current['notify_after_seconds']}s[/cyan], "
            f"spinner=[cyan]{current['spinner']}[/cyan]"
        )
        console.print(
            "[dim]Restart the session for color, theme, ascii, output mode, "
            "spinner, and keybinding changes to apply.[/dim]"
        )
        return

    console.print(f"[yellow]Usage: {escape(_UI_USAGE)}[/yellow]")


def _config_style(action_parts: list[str], session: Session, console: Console) -> None:
    from kiwimatecoder.config import OUTPUT_STYLES

    action = action_parts[0].lower() if action_parts else "show"
    rest = action_parts[1:]

    if action in {"set", "use"}:
        if not rest:
            console.print(
                "[yellow]Usage: /config style set <"
                + "|".join(OUTPUT_STYLES)
                + ">[/yellow]"
            )
            return
        try:
            style = set_output_style(rest[0])
        except ValueError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return
        session.output_style = style
        console.print(f"[green]Output style set to {style}.[/green]")
        return

    console.print(
        "Output style: "
        + f"[cyan]{escape(session.output_style)}[/cyan] "
        + f"(available: {', '.join(OUTPUT_STYLES)})"
    )


def _config_prompt(action_parts: list[str], session: Session, console: Console) -> None:
    action = action_parts[0].lower() if action_parts else "show"
    rest = action_parts[1:]

    if action in {"set", "update"}:
        text = " ".join(rest).strip()
        if not text:
            console.print("[yellow]Usage: /config prompt set <text>[/yellow]")
            return
        set_system_prompt(text)
        session.custom_system_prompt = text
        console.print("[green]Custom system prompt saved.[/green]")
        return

    if action in {"clear", "reset"}:
        set_system_prompt(None)
        session.custom_system_prompt = None
        console.print("[green]Custom system prompt cleared.[/green]")
        return

    if session.custom_system_prompt:
        console.print("[bold]Custom system prompt:[/bold]")
        console.print(escape(session.custom_system_prompt))
    else:
        console.print("[dim]No custom system prompt set.[/dim]")


def _config_cache(action_parts: list[str], console: Console) -> None:
    action = action_parts[0].lower() if action_parts else "show"

    if action in {"on", "true", "enable", "enabled"}:
        set_prompt_cache(True)
        console.print(
            "[green]Prompt caching on:[/green] native Anthropic requests will "
            "mark the system prompt and tool definitions as cache breakpoints."
        )
        return

    if action in {"off", "false", "disable", "disabled"}:
        set_prompt_cache(False)
        console.print("[green]Prompt caching off.[/green]")
        return

    if action in {"show", "status", "list"}:
        state = "on" if get_prompt_cache() else "off"
        console.print(f"Prompt caching: [cyan]{state}[/cyan]")
        console.print(
            "[dim]Applies to native Anthropic providers; OpenAI-compatible "
            "providers cache automatically.[/dim]"
        )
        return

    console.print("[yellow]Usage: /config cache \\[on|off][/yellow]")


def _config_update(action_parts: list[str], console: Console) -> None:
    action = action_parts[0].lower() if action_parts else "show"
    rest = action_parts[1:]

    if action in {"show", "list", "status"}:
        settings = get_update()
        state = "on" if settings["auto_check"] else "off"
        console.print(
            f"Update auto-check: [cyan]{state}[/cyan]\n"
            f"Check interval: [cyan]{settings['check_interval_hours']}h[/cyan]"
        )
        return

    if action in {"auto-check", "auto_check", "autocheck"}:
        if not rest:
            current = "on" if get_update()["auto_check"] else "off"
            console.print(f"Update auto-check: [cyan]{current}[/cyan]")
            return
        token = rest[0].strip().lower()
        if token in {"on", "true", "yes", "enable", "enabled"}:
            set_update(auto_check=True)
            console.print("[green]Update auto-check on.[/green]")
        elif token in {"off", "false", "no", "disable", "disabled"}:
            set_update(auto_check=False)
            console.print("[green]Update auto-check off.[/green]")
        else:
            console.print("[yellow]Usage: /config update auto-check <on|off>[/yellow]")
        return

    if action in {"interval", "check-interval", "check_interval"}:
        if not rest:
            console.print(
                f"Update check interval: [cyan]{get_update()['check_interval_hours']}h[/cyan]"
            )
            return
        try:
            set_update(check_interval_hours=float(rest[0].rstrip("h")))
        except ValueError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return
        console.print(
            f"[green]Update check interval: {get_update()['check_interval_hours']}h[/green]"
        )
        return

    console.print(
        "[yellow]Usage: /config update "
        "\\[show|auto-check <on|off>|interval <hours>][/yellow]"
    )


def _config_profile(
    action_parts: list[str], session: Session, console: Console
) -> None:
    action = action_parts[0].lower() if action_parts else "list"
    rest = action_parts[1:]

    if action in {"list", "ls"}:
        profiles = get_profiles()
        if not profiles:
            console.print(
                "[dim]No profiles saved. Save one with "
                "/config profile save <name>.[/dim]"
            )
            return
        table = Table(title="Profiles", show_header=True)
        table.add_column("Name", style="cyan")
        table.add_column("Provider")
        table.add_column("Model")
        table.add_column("Mode")
        for name in sorted(profiles):
            values = profiles[name]
            table.add_row(
                escape(name),
                escape(str(values.get("provider") or "")),
                escape(str(values.get("model") or "(provider's chosen model)")),
                escape(str(values.get("mode") or "")),
            )
        console.print(table)
        return

    if action == "show":
        if not rest:
            console.print("[yellow]Usage: /config profile show <name>[/yellow]")
            return
        profile = get_profile(rest[0])
        if profile is None:
            console.print(f"[red]Unknown profile '{escape(rest[0])}'.[/red]")
            return
        console.print(f"[bold]{escape(rest[0])}[/bold]")
        console.print_json(data=profile)
        return

    if action in {"save", "add", "capture"}:
        if not rest:
            console.print("[yellow]Usage: /config profile save <name>[/yellow]")
            return
        try:
            profile = save_profile(rest[0])
        except (ValueError, KeyError) as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return
        console.print(
            f"[green]Saved profile [cyan]{escape(rest[0])}[/cyan][/green] "
            f"({len(profile)} setting(s))."
        )
        return

    if action in {"use", "apply", "load"}:
        if not rest:
            console.print("[yellow]Usage: /config profile use <name>[/yellow]")
            return
        name = rest[0]
        try:
            profile = apply_profile(name)
        except (ValueError, KeyError) as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return
        apply_session_profile(session, profile)
        console.print(
            f"[green]Applied profile [cyan]{escape(name)}[/cyan][/green] — "
            f"provider: [cyan]{escape(session.provider_id)}[/cyan], "
            f"model: [cyan]{escape(session.model or '(none chosen)')}[/cyan], "
            f"mode: [cyan]{session.mode.value}[/cyan]."
        )
        _warn_if_no_model(session, console)
        return

    if action in {"remove", "rm", "delete"}:
        if not rest:
            console.print("[yellow]Usage: /config profile remove <name>[/yellow]")
            return
        if remove_profile(rest[0]):
            console.print(f"[green]Removed profile {escape(rest[0])}.[/green]")
        else:
            console.print(f"[dim]No profile named {escape(rest[0])}.[/dim]")
        return

    console.print(
        "[yellow]Usage: /config profile "
        "\\[list|show <name>|save <name>|use <name>|remove <name>][/yellow]"
    )


def _config_team(action_parts: list[str], console: Console) -> None:
    """Show or edit the shared team policy (global-only, no server)."""
    from kiwimatecoder import team as team_module

    action = action_parts[0].lower() if action_parts else "show"
    rest = action_parts[1:]

    if action in {"show", "status"}:
        settings = get_team()
        if not settings["policy_path"]:
            console.print("[dim]No team policy configured (optional).[/dim]")
            console.print("[dim]Set one with /config team set-policy <path>.[/dim]")
            return
        state = "enforced" if settings["enforce"] else "advisory"
        console.print(
            f"Team policy: [cyan]{escape(settings['policy_path'])}[/cyan] ({state})"
        )
        for issue in team_module.policy_issues():
            color = "red" if issue["level"] == "error" else "yellow"
            console.print(f"[{color}]{escape(issue['message'])}[/{color}]")
        try:
            policy = team_module.load_policy()
        except team_module.PolicyError:
            return
        console.print(
            "Policy keys: [cyan]"
            + (", ".join(sorted(policy)) or "none")
            + "[/cyan]"
        )
        return

    if action in {"set-policy", "set", "path"}:
        if not rest:
            console.print("[yellow]Usage: /config team set-policy <path>[/yellow]")
            return
        try:
            settings = set_team(policy_path=" ".join(rest))
        except ValueError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return
        if settings["policy_path"]:
            console.print(
                f"[green]Team policy set to[/green] "
                f"[cyan]{escape(settings['policy_path'])}[/cyan]."
            )
        else:
            console.print("[green]Team policy cleared.[/green]")
        return

    if action in {"enforce", "enforced"}:
        if not rest or rest[0].lower() not in {
            "on",
            "off",
            "true",
            "false",
            "enable",
            "disable",
        }:
            console.print("[yellow]Usage: /config team enforce on|off[/yellow]")
            return
        try:
            settings = set_team(enforce=rest[0].lower() in {"on", "true", "enable"})
        except ValueError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return
        console.print(
            "[green]Team policy "
            + ("enforced" if settings["enforce"] else "advisory")
            + ".[/green]"
        )
        return

    console.print(
        "[yellow]Usage: /config team \\[show|set-policy <path>|enforce on|off][/yellow]"
    )


def _doctor(arg: str, session: Session, console: Console) -> str:
    from kiwimatecoder import diagnostics

    diagnostics.render(diagnostics.run_checks(session), console)
    return CommandResult.CONTINUE


def _update(arg: str, session: Session, console: Console) -> str:
    """Check for updates, run the self-updater, or toggle auto-check."""
    from kiwimatecoder import updater

    parts = arg.strip().split(maxsplit=1)
    action = parts[0].lower() if parts else ""
    rest = parts[1].strip() if len(parts) > 1 else ""

    if action in {"check", "status"}:
        with console.status("Checking for updates…"):
            info = updater.check_for_update(force=True)
        if info.error:
            console.print(f"[yellow]Could not check for updates: {escape(info.error)}[/yellow]")
            return CommandResult.CONTINUE
        if info.update_available:
            if info.current_sha and info.latest_sha:
                behind = f" ({info.commits_behind} commit(s) behind)" if info.commits_behind else ""
                console.print(
                    f"[yellow]Update available:[/yellow] "
                    f"[cyan]{escape(info.current_sha)}[/cyan] → "
                    f"[cyan]{escape(info.latest_sha)}[/cyan]{behind}\n"
                    f"[dim]Run /update to install, or Ctrl+U.[/dim]"
                )
            else:
                console.print(
                    f"[yellow]Update available:[/yellow] "
                    f"[cyan]{escape(info.current_version)}[/cyan] → "
                    f"[cyan]{escape(info.latest_version)}[/cyan]\n"
                    f"[dim]Run /update to install, or Ctrl+U.[/dim]"
                )
        else:
            console.print(
                f"[green]KiwiMateCoder is up to date[/green] "
                f"(v{escape(info.current_version)})."
            )
        return CommandResult.CONTINUE

    if action == "auto-check":
        if not rest:
            settings = get_update()
            state = "on" if settings["auto_check"] else "off"
            console.print(f"Auto-update check: [cyan]{state}[/cyan]")
            return CommandResult.CONTINUE
        token = rest.lower()
        if token in {"on", "true", "yes", "enable", "enabled"}:
            set_update(auto_check=True)
            console.print("[green]Auto-update check enabled.[/green]")
        elif token in {"off", "false", "no", "disable", "disabled"}:
            set_update(auto_check=False)
            console.print("[green]Auto-update check disabled.[/green]")
        else:
            console.print("[yellow]Usage: /update auto-check \\[on|off][/yellow]")
        return CommandResult.CONTINUE

    if action in {"interval", "check-interval"}:
        if not rest:
            settings = get_update()
            console.print(
                f"Update check interval: [cyan]{settings['check_interval_hours']}h[/cyan]"
            )
            return CommandResult.CONTINUE
        try:
            set_update(check_interval_hours=float(rest.rstrip("h")))
        except ValueError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return CommandResult.CONTINUE
        settings = get_update()
        console.print(
            f"[green]Update check interval: {settings['check_interval_hours']}h[/green]"
        )
        return CommandResult.CONTINUE

    if action and not action.startswith("-"):
        console.print(
            f"[yellow]Unknown /update action '{escape(action)}'. "
            "Usage: /update \\[check|auto-check \\[on|off]|interval <hours>][/yellow]"
        )
        return CommandResult.CONTINUE

    ref = rest if rest else None
    code = updater.run_update(console, ref=ref)
    if code == 0:
        console.print(
            "[yellow]Restart KiwiMateCoder to use the updated version.[/yellow]"
        )
    return CommandResult.CONTINUE


def _config(arg: str, session: Session, console: Console,
            selector: CommandSelector | None = None,
            prompt_input: Callable[[str], str] | None = None,
            secret_input: Callable[[str], str] | None = None) -> str:
    try:
        parts = split_args(arg)
    except ValueError as exc:
        console.print(f"[red]Could not parse command: {escape(str(exc))}[/red]")
        return CommandResult.CONTINUE

    if not parts or parts[0] in {"show", "status"}:
        _config_show(session, console)
        return CommandResult.CONTINUE

    section = parts[0].lower()
    rest = parts[1:]
    if section in {"help", "?"}:
        _config_help(console)
    elif section in {"providers", "provider"}:
        _config_providers(rest, session, console)
    elif section in CONFIG_KEY_SECTIONS:
        _config_keys(rest, console, selector, prompt_input, secret_input)
    elif section == "use":
        _config_providers(["use", *rest], session, console)
    elif section == "model":
        _config_model(rest, session, console)
    elif section == "models":
        _config_models(rest, session, console)
    elif section == "mode":
        _config_mode(rest, session, console)
    elif section in {"permissions", "perm"}:
        _config_permissions(rest, session, console)
    elif section in {"commands", "command-rules", "rules"}:
        _config_commands(rest, session, console)
    elif section in {"trust", "trusted", "trusted-workspace"}:
        _config_trust(rest, session, console)
    elif section == "verify":
        _config_verify(rest, session, console)
    elif section == "budget":
        _config_budget(rest, session, console)
    elif section in {"subagents", "subagent"}:
        _config_subagents(rest, console)
    elif section == "browser":
        _config_browser(rest, console)
    elif section == "shell":
        _config_shell(rest, console)
    elif section == "sandbox":
        _config_sandbox(rest, console)
    elif section == "remote":
        _config_remote(rest, console)
    elif section == "acp":
        _config_acp(rest, console)
    elif section == "sampling":
        _config_sampling(rest, console, session)
    elif section == "web":
        _config_web(rest, console)
    elif section == "network":
        _config_network(rest, console)
    elif section == "vision":
        _config_vision(rest, console)
    elif section == "media":
        _config_media(rest, console)
    elif section == "telemetry":
        _config_telemetry(rest, console)
    elif section == "ui":
        _config_ui(rest, console)
    elif section == "style":
        _config_style(rest, session, console)
    elif section == "prompt":
        _config_prompt(rest, session, console)
    elif section in {"profile", "profiles"}:
        _config_profile(rest, session, console)
    elif section == "team":
        _config_team(rest, console)
    elif section in {"cache", "prompt-cache"}:
        _config_cache(rest, console)
    elif section == "update":
        _config_update(rest, console)
    else:
        console.print("[yellow]Unknown config command. Try /config help.[/yellow]")
    return CommandResult.CONTINUE


def _run_selector(selector: CommandSelector | None, prompt: SelectionPrompt) -> str | None:
    """Ask the interactive selector for one option, validating the reply."""
    if selector is None:
        return None
    selected = selector(prompt)
    if selected is None:
        return None
    if selected not in {option.value for option in prompt.options}:
        return None
    return selected


# ---------------------------------------------------------------------------
# Interactive /config menu
#
# Choosing a section in the bare ``/config`` menu used to re-run
# ``/config <section>`` with no action. Every section handler reads that as
# "show", so most entries only printed the current value. Each section now has
# a staged editor that gathers a choice (and, where needed, a typed value) and
# then runs the same ``/config <section> <action> <value>`` command a user
# could type, so validation, persistence, and messages stay in one place.
# ---------------------------------------------------------------------------

_MENU_DONE = "__done__"
_CLEAR_WORDS = frozenset({"clear", "none", "default", "-"})
_PREVIEW_CHARS = 48


def _onoff(value: object) -> str:
    return "on" if value else "off"


def _preview(value: object, empty: str = "(none)") -> str:
    """A one-line, length-capped rendering of a setting for menu labels."""
    text = str(value if value not in (None, "") else empty).replace("\n", " ")
    if len(text) > _PREVIEW_CHARS:
        text = text[: _PREVIEW_CHARS - 1] + "…"
    return text


@dataclass(frozen=True)
class _Setting:
    """One thing a /config section lets you change from the menu.

    ``action`` holds the /config tokens after the section name and the chosen
    value is appended through ``fmt``, so a ``toggle`` with
    ``action=("headless",)`` in the browser section runs
    ``/config browser headless on``.
    """

    key: str
    label: str
    kind: Literal["toggle", "choice", "text", "run"]
    action: tuple[str, ...] = ()
    current: Callable[[Session], str] | None = None
    choices: Callable[[], Sequence[CommandOption]] | None = None
    ask: str = ""
    fmt: str = "{}"
    # What a typed "clear" becomes; None means the setting cannot be unset.
    clear_value: str | None = None
    # For ``run``: a question to confirm first (for destructive actions).
    confirm: str = ""
    # For ``choice``: what to say when there is nothing to choose from.
    empty: str = ""


@dataclass(frozen=True)
class _Section:
    name: str
    title: str
    text: str
    settings: tuple[_Setting, ...]
    # Offer the setting list again after a change. True for independent
    # settings (media, ui); False when the entries are alternatives.
    loop: bool = True


def _values(*values: str) -> Callable[[], tuple[CommandOption, ...]]:
    return lambda: tuple(CommandOption(value, value) for value in values)


_ON_OFF = _values("on", "off")


def _toggle(
    key: str, label: str, current: Callable[[Session], str], *action: str
) -> _Setting:
    return _Setting(key, label, "toggle", action, current)


def _choice(
    key: str,
    label: str,
    current: Callable[[Session], str] | None,
    choices: Callable[[], Sequence[CommandOption]],
    *action: str,
    fmt: str = "{}",
    empty: str = "",
) -> _Setting:
    return _Setting(
        key, label, "choice", action, current, choices, fmt=fmt, empty=empty
    )


def _text(
    key: str,
    label: str,
    current: Callable[[Session], str],
    ask: str,
    *action: str,
    fmt: str = "{}",
    clear: str | None = None,
) -> _Setting:
    return _Setting(
        key, label, "text", action, current, ask=ask, fmt=fmt, clear_value=clear
    )


def _action(key: str, label: str, *action: str, confirm: str = "") -> _Setting:
    return _Setting(key, label, "run", action, confirm=confirm)


def _sampling_value(key: str) -> Callable[[Session], str]:
    def current(session: Session) -> str:
        if key == "reasoning_effort" and session.reasoning_effort:
            return _preview(session.reasoning_effort, "provider default")
        return _preview(get_sampling().get(key), "provider default")

    return current


def _budget_value(key: str, unit: str) -> Callable[[Session], str]:
    def current(_session: Session) -> str:
        value = get_budget().get(key)
        if value is None:
            return "no limit"
        return f"{value:,.0f} {unit}" if key == "max_tokens" else f"${value:g}"

    return current


def _sandbox_paths() -> list[str]:
    return list(get_sandbox()["extra_writable"])


def _media_provider_choices() -> tuple[CommandOption, ...]:
    return tuple(
        CommandOption(provider.id, f"{provider.name} ({provider.id})")
        for provider in list_provider_configs()
    )


def _mode_choices() -> tuple[CommandOption, ...]:
    return tuple(
        CommandOption(value, f"{value} — {description}")
        for value, description in _MODE_DESCRIPTIONS.items()
    )


_CONFIG_SECTIONS: dict[str, _Section] = {
    section.name: section
    for section in (
        _Section(
            "mode",
            "Default permission mode",
            "New sessions start in this mode. Use /mode to change the current one.",
            (
                _choice(
                    "set",
                    "Set the default mode",
                    lambda _s: get_default_mode(),
                    _mode_choices,
                    "set",
                ),
                _action("reset", "Reset to the built-in default", "reset"),
            ),
            loop=False,
        ),
        _Section(
            "trust",
            "Trusted workspace",
            "Let read-only tools read outside the workspace root. Writes stay "
            "sandboxed.",
            (
                _toggle(
                    "trust",
                    "Trusted workspace",
                    lambda s: _onoff(s.trusted_workspace),
                ),
            ),
        ),
        _Section(
            "verify",
            "Auto-verify",
            "A command (tests, linter) run after successful file edits; its "
            "output is fed back to the model.",
            (
                _text(
                    "set",
                    "Set the command",
                    lambda s: _preview(s.verify_command, "off"),
                    "Command to run after file edits, e.g. pytest -q",
                    "set",
                ),
                _action("clear", "Turn auto-verify off", "clear"),
            ),
            loop=False,
        ),
        _Section(
            "budget",
            "Session budget",
            "Limits for one session. Type 'clear' to remove a limit.",
            (
                _text(
                    "tokens",
                    "Token limit",
                    _budget_value("max_tokens", "tokens"),
                    "Maximum tokens for the session",
                    "tokens",
                    clear="clear",
                ),
                _text(
                    "cost",
                    "Cost limit",
                    _budget_value("max_cost_usd", "USD"),
                    "Maximum estimated spend in USD, e.g. 2.50",
                    "cost",
                    clear="clear",
                ),
                _action(
                    "clear",
                    "Remove both limits",
                    "clear",
                    confirm="Remove the token and cost limits?",
                ),
            ),
        ),
        _Section(
            "subagents",
            "Subagents",
            "The task tool that hands work to a fresh sub-conversation.",
            (
                _toggle(
                    "enable",
                    "Subagents",
                    lambda _s: _onoff(get_subagents()["enabled"]),
                    "enable",
                ),
                _text(
                    "max-steps",
                    "Max steps per subagent",
                    lambda _s: str(get_subagents()["max_steps"]),
                    "Maximum steps a subagent may take",
                    "max-steps",
                ),
                _text(
                    "model",
                    "Subagent model",
                    lambda _s: _preview(get_subagents()["model"], "session model"),
                    "Model id for subagents",
                    "model",
                    clear="clear",
                ),
            ),
        ),
        _Section(
            "sampling",
            "Sampling",
            "Unset values use the provider's defaults. Type 'clear' to unset one.",
            (
                _text(
                    "temperature",
                    "Temperature",
                    _sampling_value("temperature"),
                    "Temperature, 0 to 2",
                    "set",
                    fmt="temperature={}",
                    clear="",
                ),
                _text(
                    "top_p",
                    "Top-p",
                    _sampling_value("top_p"),
                    "Top-p, 0 to 1",
                    "set",
                    fmt="top_p={}",
                    clear="",
                ),
                _text(
                    "max_tokens",
                    "Max output tokens",
                    _sampling_value("max_tokens"),
                    "Maximum output tokens per reply",
                    "set",
                    fmt="max_tokens={}",
                    clear="",
                ),
                _choice(
                    "reasoning_effort",
                    "Reasoning effort",
                    _sampling_value("reasoning_effort"),
                    _values(*REASONING_EFFORTS),
                    "set",
                    fmt="reasoning_effort={}",
                ),
                _action("reset", "Reset everything to provider defaults", "reset"),
            ),
        ),
        _Section(
            "browser",
            "Browser automation",
            "Optional Playwright-driven browser tools.",
            (
                _toggle(
                    "enable",
                    "Browser automation",
                    lambda _s: _onoff(get_browser()["enabled"]),
                    "enable",
                ),
                _toggle(
                    "headless",
                    "Headless",
                    lambda _s: _onoff(get_browser()["headless"]),
                    "headless",
                ),
                _text(
                    "timeout",
                    "Timeout",
                    lambda _s: f"{get_browser()['timeout_ms']}ms",
                    "Browser timeout in milliseconds",
                    "timeout",
                ),
            ),
        ),
        _Section(
            "shell",
            "Shell",
            "The persistent shell and background jobs.",
            (
                _toggle(
                    "persistent",
                    "Persistent shell",
                    lambda _s: _onoff(get_shell_config()["persistent"]),
                    "persistent",
                ),
                _text(
                    "timeout",
                    "Command timeout",
                    lambda _s: f"{get_shell_config()['timeout']}s",
                    "Command timeout in seconds",
                    "timeout",
                ),
                _text(
                    "max-jobs",
                    "Background job cap",
                    lambda _s: str(get_shell_config()["max_jobs"]),
                    "Maximum concurrent background jobs",
                    "max-jobs",
                ),
            ),
        ),
        _Section(
            "sandbox",
            "Shell sandbox",
            "Run shell commands in an OS sandbox (seatbelt on macOS, bubblewrap "
            "on Linux).",
            (
                _toggle(
                    "enable",
                    "Sandbox",
                    lambda _s: _onoff(get_sandbox()["enabled"]),
                    "enable",
                ),
                _toggle(
                    "network",
                    "Network access inside the sandbox",
                    lambda _s: _onoff(get_sandbox()["network"]),
                    "network",
                ),
                _text(
                    "add-path",
                    "Add a writable path",
                    lambda _s: _preview(", ".join(_sandbox_paths())),
                    "Directory shell commands may write to",
                    "add-path",
                ),
                _choice(
                    "remove-path",
                    "Remove a writable path",
                    None,
                    lambda: tuple(CommandOption(path, path) for path in _sandbox_paths()),
                    "remove-path",
                    empty="No extra writable paths are set.",
                ),
                _action(
                    "clear-paths",
                    "Remove every extra writable path",
                    "clear-paths",
                    confirm="Remove every extra writable path?",
                ),
            ),
        ),
        _Section(
            "remote",
            "Remote execution",
            "Run shell commands over SSH or in a devcontainer/Docker container.",
            (
                _toggle(
                    "enable",
                    "Remote execution",
                    lambda _s: _onoff(get_remote()["enabled"]),
                    "enable",
                ),
                _text(
                    "host",
                    "Host",
                    lambda _s: _preview(get_remote()["host"]),
                    "SSH host",
                    "host",
                    clear="",
                ),
                _text(
                    "user",
                    "User",
                    lambda _s: _preview(get_remote()["user"]),
                    "SSH user",
                    "user",
                    clear="",
                ),
                _text(
                    "port",
                    "Port",
                    lambda _s: str(get_remote()["port"]),
                    "SSH port, 1 to 65535",
                    "port",
                ),
                _text(
                    "identity",
                    "Identity file",
                    lambda _s: _preview(get_remote()["identity"], "(default)"),
                    "Path to an SSH identity file",
                    "identity",
                    clear="",
                ),
                _text(
                    "workspace",
                    "Remote workspace",
                    lambda _s: _preview(get_remote()["workspace"], "(remote default)"),
                    "Workspace path on the remote host",
                    "workspace",
                    clear="",
                ),
                _text(
                    "devcontainer",
                    "Devcontainer",
                    lambda _s: _preview(get_remote()["devcontainer"]),
                    "Devcontainer: auto, off, or a container name",
                    "devcontainer",
                ),
            ),
        ),
        _Section(
            "acp",
            "ACP permission timeout",
            "How long the ACP server waits for an editor to answer a permission "
            "request.",
            (
                _text(
                    "timeout",
                    "Permission timeout",
                    lambda _s: f"{get_acp()['permission_timeout']}s",
                    "Permission timeout in seconds",
                    "timeout",
                ),
            ),
        ),
        _Section(
            "web",
            "Web access",
            "Limits for the web fetch and search tools.",
            (
                _text(
                    "max-chars",
                    "Max characters per fetch",
                    lambda _s: str(get_web()["max_chars"]),
                    "Maximum characters returned per fetch",
                    "max-chars",
                ),
                _text(
                    "timeout",
                    "Timeout",
                    lambda _s: f"{get_web()['timeout']:g}s",
                    "Request timeout in seconds",
                    "timeout",
                ),
                _toggle(
                    "allow-local",
                    "Allow local addresses",
                    lambda _s: _onoff(get_web()["allow_local"]),
                    "allow-local",
                ),
            ),
        ),
        _Section(
            "network",
            "Network",
            "Proxy, custom CA bundle, and offline mode.",
            (
                _text(
                    "proxy",
                    "Proxy",
                    lambda _s: _preview(get_network()["proxy"]),
                    "Proxy URL",
                    "proxy",
                    clear="clear",
                ),
                _text(
                    "ca",
                    "CA bundle",
                    lambda _s: _preview(get_network()["ca_bundle"], "system default"),
                    "Path to a CA bundle",
                    "ca",
                    clear="clear",
                ),
                _toggle(
                    "offline",
                    "Offline mode",
                    lambda _s: _onoff(get_network()["offline"]),
                    "offline",
                ),
            ),
        ),
        _Section(
            "vision",
            "Image attachments",
            "Limits for images attached to a message.",
            (
                _text(
                    "max-bytes",
                    "Max bytes per image",
                    lambda _s: f"{get_vision()['max_image_bytes']:,}",
                    "Maximum bytes per image",
                    "max-bytes",
                ),
                _text(
                    "max-images",
                    "Max images per turn",
                    lambda _s: str(get_vision()["max_images_per_turn"]),
                    "Maximum images per turn",
                    "max-images",
                ),
            ),
        ),
        _Section(
            "media",
            "Image and video generation",
            "Opt-in. Media API calls cost money; /media shows what is ready.",
            (
                _toggle(
                    "enable",
                    "Media generation",
                    lambda _s: _onoff(get_media()["enabled"]),
                    "enable",
                ),
                _choice(
                    "provider",
                    "Provider",
                    lambda _s: get_media()["provider"],
                    _media_provider_choices,
                    "provider",
                ),
                _text(
                    "model",
                    "Image model",
                    lambda _s: _preview(get_media()["model"], "none chosen"),
                    "Image model id",
                    "model",
                    clear="clear",
                ),
                _text(
                    "size",
                    "Image size",
                    lambda _s: get_media()["size"],
                    "Image size as WxH, e.g. 1024x1024",
                    "size",
                ),
                _text(
                    "video-model",
                    "Video model",
                    lambda _s: _preview(get_media()["video_model"], "none chosen"),
                    "Video model id",
                    "video-model",
                    clear="clear",
                ),
                _text(
                    "duration",
                    "Video duration",
                    lambda _s: f"{get_media()['video_duration']}s",
                    "Video duration in seconds",
                    "duration",
                ),
                _text(
                    "video-size",
                    "Video size",
                    lambda _s: _preview(get_media()["video_size"], "provider default"),
                    "Video size as WxH or a tier such as 720p",
                    "video-size",
                    clear="default",
                ),
                _text(
                    "output-dir",
                    "Output folder",
                    lambda _s: get_media()["output_dir"],
                    "Output folder, relative to the workspace",
                    "output-dir",
                ),
            ),
        ),
        _Section(
            "telemetry",
            "Telemetry and crash reports",
            "Opt-in and local only: nothing leaves this machine.",
            (
                _toggle(
                    "enable",
                    "Telemetry",
                    lambda _s: _onoff(get_telemetry()["enabled"]),
                    "enable",
                ),
                _choice(
                    "level",
                    "Level",
                    lambda _s: get_telemetry()["level"],
                    _values(*TELEMETRY_LEVELS),
                    "level",
                ),
                _text(
                    "log-file",
                    "Log file",
                    lambda _s: _preview(get_telemetry()["log_file"], "default"),
                    "Absolute path for the log file",
                    "log-file",
                    clear="",
                ),
                _text(
                    "max-bytes",
                    "Max log size",
                    lambda _s: f"{get_telemetry()['max_log_bytes']:,} bytes",
                    "Maximum log size in bytes",
                    "max-bytes",
                ),
            ),
        ),
        _Section(
            "style",
            "Output style",
            "How the model words its answers.",
            (
                _choice(
                    "style",
                    "Output style",
                    lambda s: s.output_style,
                    _values(*OUTPUT_STYLES),
                    "set",
                ),
            ),
        ),
        _Section(
            "ui",
            "Appearance and interface",
            "Color, theme, and output changes apply after you restart the session.",
            (
                _choice(
                    "theme",
                    "Theme",
                    lambda _s: get_ui()["theme"],
                    _values(*THEMES),
                    "theme",
                ),
                _choice(
                    "color",
                    "Color",
                    lambda _s: get_ui()["color"],
                    _values(*COLOR_MODES),
                    "color",
                ),
                _choice(
                    "output",
                    "Output",
                    lambda _s: get_ui()["output_mode"],
                    _values(*OUTPUT_MODES),
                    "output",
                ),
                _toggle(
                    "ascii",
                    "ASCII only",
                    lambda _s: _onoff(get_ui()["ascii"]),
                    "ascii",
                ),
                _choice(
                    "locale",
                    "Language",
                    lambda _s: get_ui()["locale"],
                    _values(*LOCALES),
                    "locale",
                ),
                _choice(
                    "keybindings",
                    "Key bindings",
                    lambda _s: get_ui()["keybindings"],
                    _values(*KEYBINDINGS),
                    "keybindings",
                ),
                _choice(
                    "notify",
                    "Notifications",
                    lambda _s: get_ui()["notify"],
                    _values(*NOTIFY_MODES),
                    "notify",
                ),
                _text(
                    "notify-after",
                    "Notify after",
                    lambda _s: f"{get_ui()['notify_after_seconds']}s",
                    "Notify when a turn runs longer than this many seconds",
                    "notify-after",
                ),
                _choice(
                    "spinner",
                    "Spinner",
                    lambda _s: get_ui()["spinner"],
                    _values(*SPINNER_MODES),
                    "spinner",
                ),
            ),
        ),
        _Section(
            "prompt",
            "Custom system prompt",
            "Text added to the system prompt of every session.",
            (
                _text(
                    "set",
                    "Set the prompt",
                    lambda s: _preview(s.custom_system_prompt),
                    "System prompt text",
                    "set",
                ),
                _action(
                    "clear",
                    "Clear the prompt",
                    "clear",
                    confirm="Remove the custom system prompt?",
                ),
            ),
            loop=False,
        ),
        _Section(
            "team",
            "Team policy",
            "A shared policy overlay file (global-only; no server).",
            (
                _text(
                    "policy",
                    "Policy file",
                    lambda _s: _preview(get_team()["policy_path"]),
                    "Path to the policy file",
                    "set-policy",
                    clear="",
                ),
                _toggle(
                    "enforce",
                    "Enforce the policy",
                    lambda _s: _onoff(get_team()["enforce"]),
                    "enforce",
                ),
            ),
        ),
        _Section(
            "cache",
            "Prompt caching",
            "Cache the system prompt and tools on native Anthropic providers.",
            (
                _toggle(
                    "cache", "Prompt caching", lambda _s: _onoff(get_prompt_cache())
                ),
            ),
        ),
        _Section(
            "update",
            "Self-update",
            "Check GitHub for a newer KiwiMateCoder on startup (cached, "
            "non-blocking).",
            (
                _toggle(
                    "auto-check",
                    "Auto-check on startup",
                    lambda _s: _onoff(get_update()["auto_check"]),
                    "auto-check",
                ),
                _text(
                    "interval",
                    "Check interval (hours)",
                    lambda _s: f"{get_update()['check_interval_hours']}h",
                    "Hours between update checks",
                    "interval",
                ),
            ),
        ),
    )
}


@dataclass
class _ConfigMenu:
    """The prompts and output a /config section editor works with."""

    session: Session
    console: Console
    selector: CommandSelector
    prompt_input: Callable[[str], str] | None = None
    multi_selector: CommandMultiSelector | None = None

    def pick(
        self,
        title: str,
        text: str,
        options: Sequence[CommandOption],
        selected: str | None = None,
    ) -> str | None:
        offered = tuple(options)
        # The cursor can only start on an offered value; "current" labels such
        # as "provider default" are not options.
        if selected not in {option.value for option in offered}:
            selected = None
        prompt = SelectionPrompt(
            title=title, text=text, options=offered, selected=selected
        )
        return _run_selector(self.selector, prompt)

    def ask(
        self,
        label: str,
        *,
        current: str | None = None,
        clearable: bool = False,
        optional: bool = False,
    ) -> str | None:
        """Read one line. None means cancelled (or empty, unless ``optional``)."""
        hints = []
        if current:
            hints.append(f"current: {current}")
        if clearable:
            hints.append("'clear' to unset")
        hints.append("Enter to skip" if optional else "Enter to cancel")
        self.console.print(
            f"[bold]{escape(label)}[/bold] [dim]({escape('; '.join(hints))})[/dim]"
        )
        reader = self.prompt_input or self.console.input
        try:
            text = reader("value> ").strip()
        except (EOFError, KeyboardInterrupt):
            self.console.print("[yellow]Cancelled.[/yellow]")
            return None
        if not text and not optional:
            self.console.print("[dim]Nothing entered; nothing changed.[/dim]")
            return None
        return text

    def confirm(self, question: str, yes_label: str) -> bool:
        return (
            self.pick(
                "Are you sure?",
                question,
                (CommandOption("yes", yes_label), CommandOption("no", "Cancel")),
                selected="no",
            )
            == "yes"
        )

    def run(self, *parts: str) -> None:
        """Run ``/config <parts>`` exactly as if it had been typed."""
        _config(
            shlex.join(parts), self.session, self.console, self.selector,
            self.prompt_input,
        )


def _menu_setting_label(menu: _ConfigMenu, setting: _Setting) -> str:
    if setting.current is None:
        return setting.label
    return f"{setting.label} — {setting.current(menu.session)}"


def _menu_apply_setting(menu: _ConfigMenu, section: _Section, setting: _Setting) -> None:
    """Gather the value for one setting and run the matching /config command."""
    head = (section.name, *setting.action)
    current = setting.current(menu.session) if setting.current else None

    if setting.kind == "run":
        if setting.confirm and not menu.confirm(setting.confirm, setting.label):
            return
        menu.run(*head)
        return

    if setting.kind == "toggle":
        value = menu.pick(
            setting.label, section.text, _ON_OFF(), selected=current
        )
    elif setting.kind == "choice":
        assert setting.choices is not None
        options = setting.choices()
        if not options:
            menu.console.print(
                f"[dim]{escape(setting.empty or 'Nothing to choose from.')}[/dim]"
            )
            return
        value = menu.pick(setting.label, section.text, options, selected=current)
    else:
        clearable = setting.clear_value is not None
        value = menu.ask(setting.ask or setting.label, current=current,
                         clearable=clearable)
        if value is not None and clearable and value.lower() in _CLEAR_WORDS:
            value = setting.clear_value
    if value is None:
        return
    menu.run(*head, setting.fmt.format(value))


def _menu_loop(
    menu: _ConfigMenu,
    title: str,
    text: str,
    build: Callable[[], Sequence[CommandOption]],
    act: Callable[[str], None],
    *,
    loop: bool,
    empty: str = "",
) -> None:
    """Offer ``build()``'s options, run ``act`` on the pick, and optionally repeat."""
    last: str | None = None
    while True:
        options = build()
        if not options:
            if empty:
                menu.console.print(f"[dim]{empty}[/dim]")
            return
        choice = menu.pick(
            title, text, (*options, CommandOption(_MENU_DONE, "Done")), selected=last
        )
        if choice is None or choice == _MENU_DONE:
            return
        last = choice
        act(choice)
        if not loop:
            return


def _menu_section(menu: _ConfigMenu, section: _Section) -> None:
    """Edit one declaratively described section."""
    settings = {setting.key: setting for setting in section.settings}
    if len(section.settings) == 1:
        _menu_apply_setting(menu, section, section.settings[0])
        return
    _menu_loop(
        menu,
        section.title,
        section.text,
        lambda: [
            CommandOption(setting.key, _menu_setting_label(menu, setting))
            for setting in section.settings
        ],
        lambda key: _menu_apply_setting(menu, section, settings[key]),
        loop=section.loop,
    )


def _custom_providers() -> list[ProviderConfig]:
    return [p for p in list_provider_configs() if p.id not in REGISTRY]


def _pick_custom_provider(menu: _ConfigMenu, title: str) -> str | None:
    providers = _custom_providers()
    if not providers:
        menu.console.print(
            "[dim]No custom providers yet. Add one first; built-in providers "
            "cannot be edited or removed.[/dim]"
        )
        return None
    return menu.pick(
        title,
        "Only providers you added can be changed.",
        [CommandOption(p.id, f"{p.name} ({p.id}) — {p.base_url}") for p in providers],
    )


_PROVIDER_EDIT_FIELDS = (
    ("name", "Display name", False),
    ("base_url", "Base URL", False),
    ("model", "Model", False),
    ("key_env", "API key environment variable", False),
    ("compat", "API style (openai or anthropic)", False),
    ("key_header", "Auth header", False),
    ("key_prefix", "Auth header prefix", True),
    ("api_version", "API version", True),
)


def _provider_edit_current(provider: ProviderConfig, field: str) -> str:
    if field == "model":
        return get_provider_model(provider.id) or ""
    return str(getattr(provider, field, "") or "")


def _menu_provider_add(menu: _ConfigMenu) -> None:
    values: list[str] = []
    for label in (
        "Provider id (short, e.g. local)",
        "Display name",
        "Base URL (OpenAI-compatible, e.g. http://localhost:1234/v1)",
        "Model id to use with it",
    ):
        value = menu.ask(label)
        if value is None:
            return
        values.append(value)
    key_env = menu.ask("API key environment variable", optional=True)
    if key_env is None:
        return
    menu.run("providers", "add", *values, *([key_env] if key_env else []))


def _menu_provider_edit(menu: _ConfigMenu) -> None:
    provider_id = _pick_custom_provider(menu, "Edit which provider?")
    if provider_id is None:
        return
    provider = get_provider_config(provider_id)
    field = menu.pick(
        f"Edit {provider_id}",
        "Choose the field to change.",
        [
            CommandOption(
                name, f"{label} — {_preview(_provider_edit_current(provider, name))}"
            )
            for name, label, _clearable in _PROVIDER_EDIT_FIELDS
        ],
    )
    if field is None:
        return
    _name, label, clearable = next(
        item for item in _PROVIDER_EDIT_FIELDS if item[0] == field
    )
    value = menu.ask(
        f"New {label.lower()}",
        current=_provider_edit_current(provider, field) or None,
        clearable=clearable,
    )
    if value is None:
        return
    if clearable and value.lower() in _CLEAR_WORDS:
        value = ""
    menu.run("providers", "edit", provider_id, f"{field}={value}")


def _menu_providers(menu: _ConfigMenu) -> None:
    def act(choice: str) -> None:
        if choice == "list":
            menu.run("providers")
        elif choice == "use":
            picked = menu.pick(
                "Use a provider",
                "Choose the provider to use.",
                [_provider_option(p) for p in list_provider_configs()],
                selected=menu.session.provider_id,
            )
            if picked is not None:
                # Same path as /provider <id>: asks for a model when none is chosen.
                _provider(picked, menu.session, menu.console, menu.selector)
        elif choice == "add":
            _menu_provider_add(menu)
        elif choice == "edit":
            _menu_provider_edit(menu)
        elif choice == "remove":
            provider_id = _pick_custom_provider(menu, "Remove which provider?")
            if provider_id is not None and menu.confirm(
                f"Remove the provider '{provider_id}'?", f"Remove {provider_id}"
            ):
                menu.run("providers", "remove", provider_id)

    _menu_loop(
        menu,
        "Providers",
        "What do you want to do?",
        lambda: [
            CommandOption("use", "Use a provider"),
            CommandOption("add", "Add a custom provider"),
            CommandOption("edit", "Edit a custom provider"),
            CommandOption("remove", "Remove a custom provider"),
            CommandOption("list", "List providers"),
        ],
        act,
        loop=False,
    )


def _menu_model(menu: _ConfigMenu) -> None:
    session = menu.session

    def act(choice: str) -> None:
        if choice == "choose":
            prompt = model_selection_prompt(session.provider, session.model, menu.console)
            if not prompt.options:
                menu.console.print(f"[yellow]{escape(prompt.empty_message)}[/yellow]")
                return
            picked = _run_selector(menu.selector, prompt)
            if picked is not None:
                menu.run("model", "set", picked)
        elif choice == "type":
            model = menu.ask("Model id", current=session.model or None)
            if model is not None:
                menu.run("model", "set", model)
        elif choice == "forget":
            menu.run("model", "reset")

    _menu_loop(
        menu,
        f"Model for {session.provider.name}",
        f"Current model: {session.model or '(none chosen)'}",
        lambda: [
            CommandOption("choose", "Choose from the provider's models"),
            CommandOption("type", "Type a model id"),
            CommandOption("forget", "Forget the chosen model"),
        ],
        act,
        loop=False,
    )


def _menu_models(menu: _ConfigMenu) -> None:
    session = menu.session
    provider_id = session.provider_id

    def choose_models(mode: str, question: str) -> None:
        models: list[str]
        if menu.multi_selector is not None:
            catalog = get_model_catalog(provider_id)
            if not catalog.models:
                menu.console.print(
                    "[dim]No models are listed yet. Refresh the catalog first.[/dim]"
                )
                return
            current = get_model_filter(provider_id)
            checklist = MultiSelectionPrompt(
                title="Choose models",
                text=question,
                options=tuple(CommandOption(m, m) for m in catalog.models),
                selected=tuple(current["models"]) if current["mode"] == mode else (),
            )
            chosen = menu.multi_selector(checklist)
            models = list(chosen or [])
        else:
            typed = menu.ask(f"{question} Model ids, separated by spaces")
            models = typed.split() if typed else []
        if not models:
            menu.console.print("[dim]No models chosen; nothing changed.[/dim]")
            return
        menu.run("models", mode, *models)

    def act(choice: str) -> None:
        if choice == "refresh":
            menu.run("models", "refresh")
        elif choice == "allow":
            choose_models("allow", "Only show these models.")
        elif choice == "deny":
            choose_models("deny", "Hide these models.")
        elif choice == "clear":
            menu.run("models", "clear")

    visibility = get_model_filter(provider_id)["mode"]
    _menu_loop(
        menu,
        f"Models for {session.provider.name}",
        f"Model visibility: {visibility}.",
        lambda: [
            CommandOption("refresh", "Refresh the model catalog from the provider"),
            CommandOption("allow", "Only show models I choose"),
            CommandOption("deny", "Hide models I choose"),
            CommandOption("clear", "Show every model (clear the filter)"),
        ],
        act,
        loop=False,
    )


def _menu_permissions(menu: _ConfigMenu) -> None:
    session = menu.session

    def build() -> list[CommandOption]:
        tools = sorted(session.always_allowed)
        if not tools:
            return []
        return [
            *(CommandOption(f"remove:{name}", f"Stop auto-approving {name}") for name in tools),
            CommandOption("clear", "Stop auto-approving every tool"),
        ]

    def act(choice: str) -> None:
        if choice == "clear":
            if menu.confirm("Remove every persisted tool approval?", "Remove all"):
                menu.run("permissions", "clear")
        else:
            menu.run("permissions", "remove", choice.removeprefix("remove:"))

    _menu_loop(
        menu,
        "Always-allowed tools",
        "Tools you approved with 'always'. Pick one to require approval again.",
        build,
        act,
        loop=True,
        empty="No persisted tool approvals. Answer 'always' at an approval "
        "prompt to add one.",
    )


def _menu_commands(menu: _ConfigMenu) -> None:
    def rules() -> list[tuple[str, str]]:
        current = get_command_rules()
        return [
            (kind, pattern) for kind in ("deny", "allow") for pattern in current[kind]
        ]

    def act(choice: str) -> None:
        if choice in {"allow", "deny"}:
            verb = "auto-approve" if choice == "allow" else "block"
            pattern = menu.ask(f"Regex for commands to {verb}")
            if pattern is not None:
                menu.run("commands", choice, pattern)
        elif choice == "remove":
            existing = rules()
            if not existing:
                menu.console.print("[dim]No command rules set.[/dim]")
                return
            picked = menu.pick(
                "Remove a rule",
                "Pick the rule to remove.",
                [
                    CommandOption(str(index), f"{kind}: {pattern}")
                    for index, (kind, pattern) in enumerate(existing)
                ],
            )
            if picked is not None:
                kind, pattern = existing[int(picked)]
                menu.run("commands", "remove", kind, pattern)
        elif choice == "clear":
            if menu.confirm("Remove every command rule?", "Remove all rules"):
                menu.run("commands", "clear")

    def build() -> list[CommandOption]:
        current = get_command_rules()
        return [
            CommandOption("allow", "Auto-approve commands matching a regex"),
            CommandOption("deny", "Block commands matching a regex"),
            CommandOption(
                "remove",
                f"Remove a rule ({len(current['deny'])} deny, {len(current['allow'])} allow)",
            ),
            CommandOption("clear", "Remove every rule"),
        ]

    _menu_loop(
        menu,
        "Shell command rules",
        "Rules apply to the run_bash tool. Deny rules win over allow rules.",
        build,
        act,
        loop=True,
    )


def _menu_profile(menu: _ConfigMenu) -> None:
    def pick_profile(title: str) -> str | None:
        profiles = get_profiles()
        if not profiles:
            menu.console.print(
                "[dim]No profiles saved. Save one first.[/dim]"
            )
            return None
        return menu.pick(
            title,
            "Profiles capture provider, model, and mode.",
            [CommandOption(name, name) for name in sorted(profiles)],
        )

    def act(choice: str) -> None:
        if choice == "save":
            name = menu.ask("Profile name (saves the current settings)")
            if name is not None:
                menu.run("profile", "save", name)
        elif choice == "use":
            name = pick_profile("Apply which profile?")
            if name is not None:
                menu.run("profile", "use", name)
        elif choice == "show":
            name = pick_profile("Show which profile?")
            if name is not None:
                menu.run("profile", "show", name)
        elif choice == "remove":
            name = pick_profile("Remove which profile?")
            if name is not None and menu.confirm(
                f"Remove the profile '{name}'?", f"Remove {name}"
            ):
                menu.run("profile", "remove", name)
        elif choice == "list":
            menu.run("profile", "list")

    _menu_loop(
        menu,
        "Configuration profiles",
        "Save the current settings, or switch to a saved set.",
        lambda: [
            CommandOption("save", "Save the current settings as a profile"),
            CommandOption("use", "Apply a saved profile"),
            CommandOption("show", "Show a saved profile"),
            CommandOption("remove", "Remove a saved profile"),
            CommandOption("list", "List saved profiles"),
        ],
        act,
        loop=False,
    )


_CONFIG_EDITORS: dict[str, Callable[[_ConfigMenu], None]] = {
    "providers": _menu_providers,
    "provider": _menu_providers,
    "model": _menu_model,
    "models": _menu_models,
    "permissions": _menu_permissions,
    "commands": _menu_commands,
    "profile": _menu_profile,
}


def _config_interact(
    session: Session,
    console: Console,
    selector: CommandSelector,
    prompt_input: Callable[[str], str] | None,
    multi_selector: CommandMultiSelector | None = None,
    secret_input: Callable[[str], str] | None = None,
) -> str:
    """Staged interactive configuration: section menu, then an editor per section."""
    section_prompt = SelectionPrompt(
        title="Configure KiwiMateCoder",
        text=(
            "Pick a setting to change it. Each one asks for the new value and "
            "saves it. Show and help only print."
        ),
        options=(
            CommandOption("show", "Show active providers, model, key, filter"),
            CommandOption("providers", "Switch, add, edit, or remove providers"),
            CommandOption("keys", "Set or remove an API key"),
            CommandOption("model", "Choose or forget the provider's model"),
            CommandOption("models", "Manage model visibility / refresh catalog"),
            CommandOption("mode", "Set the default permission mode"),
            CommandOption("permissions", "Manage tools approved with 'always'"),
            CommandOption("commands", "Manage shell command allow/deny rules"),
            CommandOption("trust", "Allow reads outside the workspace root"),
            CommandOption("verify", "Run a command after file edits (tests, linter)"),
            CommandOption("budget", "Set session token and cost limits"),
            CommandOption("subagents", "Subagent task tool and its step limit"),
            CommandOption("sampling", "Set temperature/top_p/max_tokens"),
            CommandOption("browser", "Optional Playwright browser automation"),
            CommandOption("shell", "Persistent shell and background job settings"),
            CommandOption("sandbox", "OS sandbox for shell commands"),
            CommandOption("remote", "SSH/devcontainer command execution"),
            CommandOption("acp", "ACP editor-integration permission timeout"),
            CommandOption("web", "Web fetch/search limits and local access"),
            CommandOption("network", "Proxy, custom CA bundle, and offline mode"),
            CommandOption("vision", "Image attachment size and count limits"),
            CommandOption(
                "media", "Opt-in image and video generation (provider/models/size)"
            ),
            CommandOption("telemetry", "Opt-in local telemetry and crash reports"),
            CommandOption("style", "Set the output style"),
            CommandOption(
                "ui",
                "Theme, color, output, ASCII, locale, keys, notify, and spinners",
            ),
            CommandOption("prompt", "Set or clear a custom system prompt"),
            CommandOption("profile", "Save or apply configuration profiles"),
            CommandOption("team", "Load a shared team policy overlay"),
            CommandOption("cache", "Toggle Anthropic prompt caching"),
            CommandOption(
                "update",
                "Configure the periodic update check (auto-check, interval)",
            ),
            CommandOption("help", "Show all /config commands"),
        ),
    )
    section = _run_selector(selector, section_prompt)
    if section is None:
        return CommandResult.CONTINUE

    if section == "show":
        _config_show(session, console)
        return CommandResult.CONTINUE
    if section == "help":
        _config_help(console)
        return CommandResult.CONTINUE
    if section == "keys":
        provider_prompt = SelectionPrompt(
            title="Choose a provider",
            text="Which provider's API key do you want to change?",
            options=tuple(
                CommandOption(
                    provider.id,
                    provider.name,
                    group=EXPERIMENTAL_GROUP if provider.experimental else None,
                )
                for provider in list_provider_configs()
            ),
            selected=session.provider_id,
        )
        provider_id = _run_selector(selector, provider_prompt)
        if provider_id is None:
            return CommandResult.CONTINUE
        _config_key_enter(provider_id, console, selector, prompt_input, secret_input)
        return CommandResult.CONTINUE

    menu = _ConfigMenu(session, console, selector, prompt_input, multi_selector)
    editor = _CONFIG_EDITORS.get(section)
    if editor is not None:
        editor(menu)
        return CommandResult.CONTINUE
    spec = _CONFIG_SECTIONS.get(section)
    if spec is not None:
        _menu_section(menu, spec)
    return CommandResult.CONTINUE


def _cost(arg: str, session: Session, console: Console) -> str:
    from kiwimatecoder.pricing import estimate_cost, find_price

    total = session.prompt_tokens + session.completion_tokens
    is_local = session.provider.is_local
    price = find_price(session.model, session.provider_id, is_local=is_local)
    cost = estimate_cost(
        session.prompt_tokens,
        session.completion_tokens,
        session.model,
        session.provider_id,
        is_local=is_local,
    )
    table = Table(title="Session Token & Cost Usage", show_header=True)
    table.add_column("Metric", style="cyan")
    table.add_column("Value", justify="right")
    table.add_row("Model", escape(f"{session.provider_id}:{session.model}"))
    table.add_row("Prompt Tokens", f"{session.prompt_tokens:,}")
    table.add_row("Completion Tokens", f"{session.completion_tokens:,}")
    table.add_row("Total Tokens", f"[bold]{total:,}[/bold]")
    if is_local:
        table.add_row("Estimated Cost (USD)", "~$0.0000 [dim](local provider)[/dim]")
    elif price is None:
        table.add_row("Estimated Cost (USD)", "[dim]unknown model — no price entry[/dim]")
    else:
        cost_text = f"~${cost:.4f}" if cost is not None else "—"
        rates = f"${price.input_per_mtok:g} in / ${price.output_per_mtok:g} out per Mtok"
        table.add_row("Estimated Cost (USD)", f"{cost_text} [dim]({rates})[/dim]")
    table.add_row("Conversation History Messages", f"{len(session.messages)}")
    window = max(1, session.context_window)
    used = session.estimated_history_tokens
    table.add_row(
        "Context Gauge",
        f"~{used * 100 // window}% of {window:,} tokens",
    )
    table.add_row("Estimated Context Tokens", f"~{used:,}")
    console.print(table)
    return CommandResult.CONTINUE


def _save(arg: str, session: Session, console: Console) -> str:
    try:
        dest = save_session(session, arg.strip() or None)
        console.print(
            f"[green]Session saved to [bold]{escape(str(dest.name))}[/bold] "
            f"({len(session.messages)} messages, {session.total_tokens:,} tokens).[/green]"
        )
    except Exception as exc:
        console.print(f"[red]Failed to save session: {escape(str(exc))}[/red]")
    return CommandResult.CONTINUE


def _load(arg: str, session: Session, console: Console) -> str:
    if not arg.strip():
        return _sessions("", session, console)
    try:
        loaded = load_session(
            arg.strip(), workspace_root=session.workspace_root, require_provider=True
        )
        session.messages = loaded.messages
        session.provider_id = loaded.provider_id
        session.model = loaded.model
        session.mode = loaded.mode
        session.prompt_tokens = loaded.prompt_tokens
        session.completion_tokens = loaded.completion_tokens
        session.touched_files = loaded.touched_files
        session.context_files = loaded.context_files
        session.active_provider_ids = loaded.active_provider_ids
        session.models = loaded.models
        session.always_allowed = set(loaded.always_allowed)
        session.always_allowed.update(get_always_allowed_tools())
        session.output_style = loaded.output_style
        session.custom_system_prompt = loaded.custom_system_prompt
        session.command_rules = loaded.command_rules or get_command_rules()
        session.dry_run = loaded.dry_run
        session.todos = list(loaded.todos)
        session.trusted_workspace = loaded.trusted_workspace
        session.verify_command = loaded.verify_command
        session.compact_at_tokens = loaded.compact_at_tokens
        session.context_window = loaded.context_window
        console.print(
            f"[green]Loaded session [bold]{escape(str(arg.strip()))}[/bold]: "
            f"{len(session.messages)} messages, provider={escape(str(session.provider_id))}:{escape(str(session.model))}[/green]"
        )
        _warn_if_no_model(session, console)
    except Exception as exc:
        console.print(f"[red]Failed to load session: {escape(str(exc))}[/red]")
    return CommandResult.CONTINUE


def _sessions(arg: str, session: Session, console: Console) -> str:
    saved = list_saved_sessions()
    if not saved:
        console.print("[dim]No saved sessions found in ~/.kiwimatecoder/sessions/[/dim]")
        return CommandResult.CONTINUE
    table = Table(title="Saved Sessions", show_header=True)
    table.add_column("Name", style="cyan", no_wrap=True)
    table.add_column("Provider / Model")
    table.add_column("Messages", justify="right")
    table.add_column("Tokens", justify="right")
    table.add_column("Saved At", style="dim")
    for s in saved:
        prov_model = f"{s['provider']}:{s['model']}" if s["model"] else s["provider"]
        table.add_row(
            escape(s["name"]),
            escape(prov_model),
            str(s["messages"]),
            f"{s['tokens']:,}",
            str(s["saved_at"]).split(".")[0].replace("T", " "),
        )
    console.print(table)
    console.print("[dim]Use /load <name> to resume a session.[/dim]")
    return CommandResult.CONTINUE


def _fork(arg: str, session: Session, console: Console) -> str:
    try:
        path = fork_session(session, arg.strip() or None)
    except Exception as exc:
        console.print(f"[red]Failed to fork session: {escape(str(exc))}[/red]")
        return CommandResult.CONTINUE
    console.print(
        f"[green]Forked session to [bold]{escape(str(path.name))}[/bold][/green] "
        f"({len(session.messages)} messages)."
    )
    return CommandResult.CONTINUE


def _export(arg: str, session: Session, console: Console) -> str:
    if arg.strip():
        candidate = Path(arg.strip()).expanduser()
        destination = (
            candidate
            if candidate.is_absolute()
            else session.workspace_root / candidate
        )
    else:
        stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        destination = session.workspace_root / f"session_{stamp}.md"
    try:
        destination.write_text(
            export_session_markdown(session), encoding="utf-8"
        )
    except OSError as exc:
        console.print(f"[red]Failed to export session: {escape(str(exc))}[/red]")
        return CommandResult.CONTINUE
    console.print(f"[green]Exported session to [bold]{escape(str(destination))}[/bold].[/green]")
    return CommandResult.CONTINUE


_SHARE_USAGE = (
    "/share [gist] [--include-tool-output] | "
    "/share import <path> [--name NAME]"
)


def _share(arg: str, session: Session, console: Console) -> str:
    """Write (or gist) a redacted share bundle, or import one."""
    from kiwimatecoder import share as share_module

    try:
        parts = split_args(arg)
    except ValueError as exc:
        console.print(f"[red]Could not parse command: {escape(str(exc))}[/red]")
        return CommandResult.CONTINUE
    include_tool_output = "--include-tool-output" in parts
    parts = [part for part in parts if part != "--include-tool-output"]

    if parts and parts[0].lower() == "import":
        rest = parts[1:]
        path: str | None = None
        name: str | None = None
        index = 0
        while index < len(rest):
            if rest[index] in {"--name", "-n"} and index + 1 < len(rest):
                name = rest[index + 1]
                index += 2
            elif path is None:
                path = rest[index]
                index += 1
            else:
                index += 1
        if not path:
            console.print(f"[yellow]Usage: {escape(str(_SHARE_USAGE))}[/yellow]")
            return CommandResult.CONTINUE
        try:
            saved = share_module.import_share(path, name)
        except (share_module.ShareError, OSError, ValueError) as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return CommandResult.CONTINUE
        console.print(
            f"[green]Imported session as [cyan]{escape(str(saved.stem))}[/cyan].[/green] "
            f"Load it with /load {escape(str(saved.stem))}."
        )
        return CommandResult.CONTINUE

    to_gist = bool(parts) and parts[0].lower() == "gist"
    if parts and not to_gist:
        console.print(f"[yellow]Usage: {escape(str(_SHARE_USAGE))}[/yellow]")
        return CommandResult.CONTINUE
    if to_gist:
        ok, detail = share_module.share_to_gist(
            session, include_tool_output=include_tool_output
        )
        if not ok:
            console.print(f"[red]{escape(str(detail))}[/red]")
            return CommandResult.CONTINUE
        console.print(f"[green]Shared as a secret gist:[/green] {escape(str(detail))}")
        return CommandResult.CONTINUE
    try:
        bundle_path = share_module.write_share(
            session, include_tool_output=include_tool_output
        )
    except OSError as exc:
        console.print(f"[red]Failed to write share bundle: {escape(str(exc))}[/red]")
        return CommandResult.CONTINUE
    console.print(
        f"[green]Wrote redacted share bundle to [bold]{escape(str(bundle_path))}[/bold].[/green]"
    )
    console.print(
        "[dim]Tool output is omitted by default; pass --include-tool-output "
        "to include it (redacted and truncated).[/dim]"
    )
    return CommandResult.CONTINUE


_SYNC_USAGE = "/sync [status|push|pull]"

_SYNC_ACTION_DESCRIPTIONS = {
    "status": "Show local/remote session counts and pending changes.",
    "push": "Copy local sessions into the shared sync folder.",
    "pull": "Copy newer shared sessions into the local sessions directory.",
}


def _sync(arg: str, session: Session, console: Console) -> str:
    from kiwimatecoder import sync as sync_module

    action = arg.strip().lower() or "status"
    if action in {"status", "show", "ls", "list"}:
        console.print(
            sync_module.status().summary(), markup=False, highlight=False
        )
        return CommandResult.CONTINUE
    try:
        if action == "push":
            report = sync_module.push()
        elif action == "pull":
            report = sync_module.pull()
        else:
            console.print(f"[yellow]Usage: {escape(str(_SYNC_USAGE))}[/yellow]")
            return CommandResult.CONTINUE
    except sync_module.SyncError as exc:
        console.print(f"[yellow]{escape(str(exc))}[/yellow]")
        return CommandResult.CONTINUE
    for line in report.lines:
        console.print(line, markup=False, highlight=False)
    for error in report.errors:
        console.print(f"[yellow]{escape(str(error))}[/yellow]")
    console.print(
        report.summary(), markup=False, highlight=False
    )
    return CommandResult.CONTINUE


def _undo(arg: str, session: Session, console: Console) -> str:
    if not session.checkpoints:
        console.print(
            "[dim]No checkpoints yet. File edits are checkpointed as they run.[/dim]"
        )
        return CommandResult.CONTINUE
    count = 1
    token = arg.strip()
    if token:
        try:
            count = int(token)
        except ValueError:
            console.print("[yellow]Usage: /undo \\[count][/yellow]")
            return CommandResult.CONTINUE
    restored = session.undo_checkpoints(count)
    if not restored:
        console.print("[dim]Nothing to undo.[/dim]")
        return CommandResult.CONTINUE
    for item in restored:
        console.print(f"[green]Undid[/green] {escape(str(item.label))} [dim](#{escape(str(item.id))})[/dim]")
    paths = sorted({path for item in restored for path in item.paths})
    if paths:
        console.print(
            "[dim]Restored:[/dim] " + ", ".join(escape(path) for path in paths)
        )
    return CommandResult.CONTINUE


def _checkpoints(arg: str, session: Session, console: Console) -> str:
    if not session.checkpoints:
        console.print("[dim]No checkpoints captured this session.[/dim]")
        return CommandResult.CONTINUE
    table = Table(title="Checkpoints", show_header=True)
    table.add_column("#", style="cyan", justify="right")
    table.add_column("Action")
    table.add_column("Files")
    table.add_column("Captured", style="dim")
    for item in session.checkpoints:
        table.add_row(
            str(item.id),
            escape(item.label),
            escape(", ".join(item.paths) or "-"),
            item.created_at.split(".")[0].replace("T", " "),
        )
    console.print(table)
    console.print("[dim]Use /undo \\[count] to restore.[/dim]")
    return CommandResult.CONTINUE


def _todos(arg: str, session: Session, console: Console) -> str:
    if not session.todos:
        console.print(
            "[dim]No task list yet. The agent creates one for multi-step work.[/dim]"
        )
        return CommandResult.CONTINUE
    labels = {
        "pending": "[dim]pending[/dim]",
        "in_progress": "[yellow]in progress[/yellow]",
        "completed": "[green]done[/green]",
    }
    table = Table(title="Task list", show_header=True)
    table.add_column("Status")
    table.add_column("Task")
    for todo in session.todos:
        status = str(todo.get("status") or "pending")
        table.add_row(
            labels.get(status) or escape(status), escape(str(todo.get("content") or ""))
        )
    console.print(table)
    return CommandResult.CONTINUE


_MEMORY_USAGE = "/memory [list|add <text>|add-user <text>|clear project|user]"


def _memory(arg: str, session: Session, console: Console) -> str:
    parts = arg.strip().split(maxsplit=1)
    action = parts[0].lower() if parts else "list"
    rest = parts[1].strip() if len(parts) > 1 else ""

    if action in {"list", "show", "ls"}:
        settings = get_memory()
        state = "on" if settings["enabled"] else "off"
        console.print(
            f"Memory: [cyan]{state}[/cyan] "
            f"(prompt budget {settings['max_bytes']} bytes)"
        )
        for scope in memory_module.SCOPES:
            path = memory_module.memory_path(scope, session.workspace_root)
            text = memory_module.read_memory(
                scope, session.workspace_root, settings["max_bytes"]
            )
            console.print(f"\n[bold]{scope}[/bold] [dim]{escape(str(path))}[/dim]")
            if text:
                console.print(text, markup=False, highlight=False)
            else:
                console.print("[dim](empty)[/dim]")
        return CommandResult.CONTINUE

    if action in {"add", "remember"}:
        if not rest:
            console.print("[yellow]Usage: /memory add <text>[/yellow]")
            return CommandResult.CONTINUE
        return _memory_append("project", rest, session, console)

    if action in {"add-user", "user-add", "add_user"}:
        if not rest:
            console.print("[yellow]Usage: /memory add-user <text>[/yellow]")
            return CommandResult.CONTINUE
        return _memory_append("user", rest, session, console)

    if action in {"clear", "remove", "reset"}:
        scope = rest.lower() or "project"
        if scope not in memory_module.SCOPES:
            console.print(
                f"[red]Unknown memory scope '{escape(scope)}'. Choose: project, user.[/red]"
            )
            return CommandResult.CONTINUE
        if memory_module.clear_memory(scope, session.workspace_root):
            console.print(f"[green]Cleared {scope} memory.[/green]")
        else:
            console.print(f"[dim]No {scope} memory to clear.[/dim]")
        return CommandResult.CONTINUE

    console.print(f"[yellow]Usage: {escape(str(_MEMORY_USAGE))}[/yellow]")
    return CommandResult.CONTINUE


def _memory_append(
    scope: str, text: str, session: Session, console: Console
) -> str:
    try:
        path = memory_module.append_memory(scope, session.workspace_root, text)
    except ValueError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        return CommandResult.CONTINUE
    console.print(f"[green]Saved to {scope} memory:[/green] {escape(str(path))}")
    return CommandResult.CONTINUE


_INDEX_USAGE = "/index [status|build|clear]"


def _format_bytes(size: int) -> str:
    if size < 1024:
        return f"{size} B"
    if size < 1024 * 1024:
        return f"{size / 1024:.1f} KB"
    return f"{size / (1024 * 1024):.1f} MB"


def _index(arg: str, session: Session, console: Console) -> str:
    from kiwimatecoder import config as config_module
    from kiwimatecoder.index import builder
    from kiwimatecoder.index.store import clear_store, index_status

    action = arg.strip().lower() or "status"
    try:
        if action in {"status", "show", "list", "ls"}:
            status = index_status(session.workspace_root)
            state = "on" if status.enabled else "off"
            console.print(
                f"Codebase index: [cyan]{state}[/cyan]\n"
                f"Files indexed: [cyan]{status.files}[/cyan] "
                f"([yellow]{status.stale}[/yellow] stale)\n"
                f"Terms: [cyan]{status.terms}[/cyan]\n"
                f"Store: [cyan]{_format_bytes(status.size_bytes)}[/cyan] "
                f"[dim]{escape(str(status.path))}[/dim]\n"
                f"Embeddings: [cyan]{'on' if status.embeddings else 'off'}[/cyan]"
            )
            return CommandResult.CONTINUE
        if action in {"build", "update", "refresh"}:
            if not config_module.get_index()["enabled"]:
                console.print(
                    "[yellow]Codebase indexing is disabled. Set "
                    '"index": {"enabled": true} in the config to enable it.[/yellow]'
                )
                return CommandResult.CONTINUE
            stats = builder.build_index(session.workspace_root)
            console.print(
                f"[green]Indexed {stats.files} file(s):[/green] "
                f"{stats.added} added, {stats.updated} updated, "
                f"{stats.removed} removed, {stats.unchanged} unchanged "
                f"([cyan]{stats.terms}[/cyan] terms)."
            )
            return CommandResult.CONTINUE
        if action in {"clear", "remove", "delete", "reset"}:
            if clear_store(session.workspace_root):
                console.print("[green]Codebase index cleared.[/green]")
            else:
                console.print("[dim]No codebase index to clear.[/dim]")
            return CommandResult.CONTINUE
    except OSError as exc:
        console.print(f"[red]Codebase index unavailable: {escape(str(exc))}[/red]")
        return CommandResult.CONTINUE
    console.print(f"[yellow]Usage: {escape(str(_INDEX_USAGE))}[/yellow]")
    return CommandResult.CONTINUE


def _compact(arg: str, session: Session, console: Console) -> str:
    target: int | None = None
    token = arg.strip()
    if token:
        try:
            target = int(token)
        except ValueError:
            console.print("[yellow]Usage: /compact \\[token_budget][/yellow]")
            return CommandResult.CONTINUE

    result = session.compact(target)
    window = max(1, session.context_window)
    if result["before"] <= result["after"] and result["after"] <= result["budget"]:
        console.print(
            f"[dim]History already within budget "
            f"(~{result['after']:,} / {result['budget']:,} tokens).[/dim]"
        )
    else:
        console.print(
            f"[green]Compacted history:[/green] ~{result['before']:,} → "
            f"~{result['after']:,} tokens (budget {result['budget']:,})."
        )
    console.print(
        f"[dim]Context gauge: ~{result['after'] * 100 // window}% of "
        f"{window:,} window.[/dim]"
    )
    return CommandResult.CONTINUE


def _jobs(arg: str, session: Session, console: Console) -> str:
    """List, inspect, cancel, tick, or start detached agent jobs."""
    from kiwimatecoder import jobs as jobs_module

    try:
        parts = split_args(arg)
    except ValueError as exc:
        console.print(f"[red]Could not parse command: {escape(str(exc))}[/red]")
        return CommandResult.CONTINUE

    action = parts[0].lower() if parts else "list"
    rest = parts[1:]

    if action in {"list", "ls"}:
        records = jobs_module.list_jobs(refresh=True)
        if not records:
            console.print("[dim]No background jobs.[/dim]")
            return CommandResult.CONTINUE
        table = Table(title="Background jobs", show_header=True)
        table.add_column("id", style="cyan", no_wrap=True)
        table.add_column("status")
        table.add_column("created", no_wrap=True)
        table.add_column("prompt", overflow="fold")
        for job in records:
            style = {
                "running": "yellow",
                "succeeded": "green",
                "failed": "red",
                "cancelled": "dim",
            }.get(job.status, "white")
            table.add_row(
                job.id,
                f"[{style}]{job.status}[/{style}]",
                job.created_at,
                escape(_shorten(job.prompt, 60)),
            )
        console.print(table)
        return CommandResult.CONTINUE

    if action == "show":
        if not rest:
            console.print("[yellow]Usage: /jobs show <id>[/yellow]")
            return CommandResult.CONTINUE
        record = jobs_module.refresh_job(rest[0]) or jobs_module.get_job(rest[0])
        if record is None:
            console.print(f"[red]Unknown job '{escape(str(rest[0]))}'.[/red]")
            return CommandResult.CONTINUE
        console.print(f"ID: [cyan]{escape(str(record.id))}[/cyan]")
        console.print(f"Status: [bold]{record.status}[/bold]")
        console.print(f"Prompt: {escape(record.prompt)}")
        console.print(f"Workspace: {escape(record.workspace)}")
        console.print(f"Mode: {escape(str(record.mode))}")
        if record.finished_at:
            console.print(f"Finished: {record.finished_at}")
        if record.exit_code is not None:
            console.print(f"Exit code: {record.exit_code}")
        if record.error:
            console.print(f"[red]Error: {escape(record.error)}[/red]")
        if record.result:
            console.print(Panel(escape(record.result), title="Result"))
        console.print(f"[dim]Output: {escape(str(record.output_path))}[/dim]")
        return CommandResult.CONTINUE

    if action == "cancel":
        if not rest:
            console.print("[yellow]Usage: /jobs cancel <id>[/yellow]")
            return CommandResult.CONTINUE
        record = jobs_module.cancel_job(rest[0])
        if record is None:
            console.print(f"[red]Unknown job '{escape(str(rest[0]))}'.[/red]")
            return CommandResult.CONTINUE
        console.print(
            f"[green]Job[/green] [cyan]{escape(str(record.id))}[/cyan] is now "
            f"[bold]{record.status}[/bold]."
        )
        return CommandResult.CONTINUE

    if action == "tick":
        skipped: list[tuple[Any, str]] = []
        started = jobs_module.run_due_jobs(skipped=skipped)
        if not started and not skipped:
            console.print("[dim]No jobs are due.[/dim]")
            return CommandResult.CONTINUE
        for job in started:
            console.print(
                f"[green]Started[/green] [cyan]{escape(str(job.id))}[/cyan] "
                f"([dim]{escape(_shorten(job.prompt, 60))}[/dim])"
            )
        for job, reason in skipped:
            console.print(
                f"[yellow]Skipped[/yellow] [cyan]{escape(str(job.id))}[/cyan]: {escape(reason)}"
            )
        return CommandResult.CONTINUE

    if action == "run":
        prompt = " ".join(rest).strip()
        if not prompt:
            console.print("[yellow]Usage: /jobs run <prompt>[/yellow]")
            return CommandResult.CONTINUE
        try:
            record = jobs_module.start_job(
                prompt,
                workspace=session.workspace_root,
                provider=session.provider_id,
                model=session.model,
            )
        except (ValueError, KeyError, jobs_module.JobError) as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return CommandResult.CONTINUE
        console.print(
            f"[green]Started job[/green] [cyan]{escape(str(record.id))}[/cyan] "
            f"([dim]{escape(_shorten(record.prompt, 60))}[/dim]). "
            f"Use /jobs show {escape(str(record.id))} to track it."
        )
        return CommandResult.CONTINUE

    console.print(
        "[yellow]Usage: /jobs \\[list|show <id>|cancel <id>|tick|run <prompt>][/yellow]"
    )
    return CommandResult.CONTINUE


def _shorten(text: str, limit: int) -> str:
    cleaned = " ".join(str(text).split())
    return cleaned if len(cleaned) <= limit else f"{cleaned[: limit - 3]}..."


def _split_media_options(
    arg: str, allowed: dict[str, str]
) -> tuple[dict[str, str], str]:
    """Pull leading ``--name value`` / ``--name=value`` options off ``arg``.

    Everything after the options is the prompt, verbatim (quotes and all); a
    bare ``--`` ends option parsing so a prompt may itself start with dashes.
    Raises ``ValueError`` with a user-facing message for unknown options.
    """
    options: dict[str, str] = {}
    rest = arg.strip()
    while rest.startswith("--"):
        token, _, remainder = rest.partition(" ")
        remainder = remainder.lstrip()
        if token == "--":
            rest = remainder
            break
        name, has_value, value = token[2:].partition("=")
        if name not in allowed:
            known = ", ".join(f"--{key}" for key in allowed)
            raise ValueError(
                f"Unknown option --{name}. Options: {known} (use `--` before a "
                "prompt that starts with dashes)."
            )
        if not has_value:
            value, _, remainder = remainder.partition(" ")
            remainder = remainder.lstrip()
        if not value:
            raise ValueError(f"--{name} needs a value ({allowed[name]}).")
        options[name] = value
        rest = remainder
    return options, rest.strip()


def _display_output(path: Path, session: Session) -> str:
    return display_path(path, session.workspace_root)


def _run_media_call(
    console: Console, label: str, work: Callable[[Callable[[str], None]], Any]
) -> tuple[Any, float]:
    """Run ``work`` under a spinner; returns ``(result, elapsed seconds)``.

    ``work`` receives an ``update(text)`` callable that changes the spinner
    label. Exceptions (including Ctrl+C) propagate to the caller.
    """
    started = time.monotonic()
    # Spinner text is parsed as markup by Rich, outside render_str. The label and
    # the progress updates carry model names, job ids and server status text.
    with console.status(f"{escape(label)}…") as status:
        result = work(lambda text: status.update(escape(text)))
    return result, time.monotonic() - started


def _media_disabled_hint(console: Console) -> None:
    console.print(
        "[yellow]Media generation is disabled.[/yellow] Enable it with "
        "/config media enable on (or config media enable on)."
    )


_IMAGE_OPTIONS = {"size": "WxH, e.g. 1024x1024", "model": "image model id"}
_VIDEO_OPTIONS = {
    "duration": "whole seconds",
    "size": "WxH or a tier like 720p",
    "model": "video model id",
    "image": "workspace image to animate as the first frame",
}


def _media_provider_config(console: Console) -> ProviderConfig | None:
    """The provider media is currently set to use, or None (after saying why)."""
    provider_id = get_media()["provider"]
    try:
        return get_provider_config(provider_id)
    except KeyError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        return None


def _save_media_model(
    kind: str, provider: ProviderConfig, model: str, console: Console
) -> bool:
    try:
        set_media_model(provider.id, kind, model)
    except ValueError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        return False
    console.print(
        f"{kind.capitalize()} model for {escape(provider.name)} set to "
        f"[cyan]{escape(model)}[/cyan]."
    )
    return True


def _pick_media_model(
    kind: str,
    provider: ProviderConfig,
    current: str,
    console: Console,
    selector: CommandSelector,
) -> str:
    """Offer ``provider``'s ``kind`` models, save the pick, and return it ("" if none)."""
    prompt = model_selection_prompt(provider, current, console, kind=kind)
    if not prompt.options:
        console.print(f"[yellow]{escape(prompt.empty_message)}[/yellow]")
        return ""
    chosen = _run_selector(selector, prompt)
    if not chosen:
        return ""
    return chosen if _save_media_model(kind, provider, chosen, console) else ""


def _print_media_models(
    kind: str,
    provider: ProviderConfig,
    models: Sequence[str],
    current: str,
    console: Console,
    title: str,
) -> None:
    if not models:
        console.print(
            f"[yellow]{escape(title)}: no {kind} models listed.[/yellow] Type one "
            f"by name with /{kind} model <id>."
        )
        return
    table = Table(title=escape(title), show_header=True)
    table.add_column("model", style="cyan")
    table.add_column("")
    for model in models:
        table.add_row(escape(model), "active" if model == current else "")
    console.print(table)


def _media_model(
    kind: str, arg: str, console: Console, selector: CommandSelector | None
) -> None:
    """``/image model`` and ``/video model``: show, list, refresh, search, or set."""
    provider = _media_provider_config(console)
    if provider is None:
        return
    current = get_media_model(provider.id, kind)
    parts = arg.strip().split(maxsplit=1)
    action = parts[0].lower() if parts else ""
    rest = parts[1].strip() if len(parts) > 1 else ""

    if not action:
        console.print(
            f"Current {kind} model for {escape(provider.name)}: "
            f"[cyan]{escape(current or '(none chosen)')}[/cyan]"
        )
        return

    if action in _MODEL_REFRESH_WORDS or action in _MODEL_LIST_WORDS:
        if action in _MODEL_LIST_WORDS and selector is not None:
            _pick_media_model(kind, provider, current, console, selector)
            return
        catalog = _provider_catalog(
            provider,
            current,
            console,
            force=action in _MODEL_REFRESH_WORDS,
            verbose=action in _MODEL_REFRESH_WORDS,
            kind=kind,
        )
        visible = apply_model_filter(provider.id, catalog.models, kind=kind)
        _print_media_models(
            kind,
            provider,
            visible,
            current,
            console,
            f"{provider.name} {kind} models ({_catalog_status(catalog)})",
        )
        return

    if action in _MODEL_SEARCH_WORDS:
        if not rest:
            console.print(f"[yellow]Usage: /{kind} model search <term>[/yellow]")
            return
        with console.status(f"Searching {escape(provider.name)} {kind} models…"):
            matches = search_model_catalog(
                provider.id, rest, refresh=True, keep=(current,), kind=kind
            )
        if not matches:
            console.print(
                f"[yellow]No {kind} models match '{escape(rest)}' for "
                f"{escape(provider.name)}.[/yellow] Type an id with "
                f"/{kind} model <id>."
            )
            return
        if selector is not None:
            prompt = SelectionPrompt(
                title=f"Search: {rest}",
                text=(
                    f"{len(matches)} match(es) from {provider.name} "
                    f"({provider.id}).\nCurrent {kind} model: {current or '(none chosen)'}"
                ),
                options=tuple(CommandOption(model, model) for model in matches),
                selected=current if current in matches else None,
            )
            chosen = _run_selector(selector, prompt)
            if chosen:
                _save_media_model(kind, provider, chosen, console)
            return
        _print_media_models(
            kind, provider, matches, current, console, f"{len(matches)} match(es) for '{rest}'"
        )
        return

    if rest:
        # A model id is one word; "/image model a red fox" is a mistyped prompt.
        console.print(
            f"[yellow]Usage: /{kind} model "
            f"{escape('[list|refresh|search <term>|<id>]')}[/yellow]"
        )
        return
    _save_media_model(kind, provider, arg.strip(), console)


def _image(
    arg: str,
    session: Session,
    console: Console,
    selector: CommandSelector | None = None,
) -> str:
    """Generate an image from a prompt and attach it to the next message."""
    words = arg.split(None, 1)
    if words and words[0].lower() == "model":
        _media_model("image", words[1] if len(words) > 1 else "", console, selector)
        return CommandResult.CONTINUE
    settings = get_media()
    if not settings["enabled"]:
        _media_disabled_hint(console)
        return CommandResult.CONTINUE
    try:
        options, prompt = _split_media_options(arg, _IMAGE_OPTIONS)
    except ValueError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        return CommandResult.CONTINUE
    if not prompt:
        console.print(
            "[yellow]Usage: /image [--size WxH] [--model <id>] <prompt>[/yellow]\n"
            f"[yellow]       /image model {escape('[list|refresh|search <term>|<id>]')}"
            "[/yellow]\n"
            f"[dim]Now: {escape(str(settings['provider']))}/"
            f"{escape(str(settings['model'] or 'no model chosen'))} at "
            f"{settings['size']}. Example: /image a red fox reading a book[/dim]"
        )
        return CommandResult.CONTINUE

    model = options.get("model") or settings["model"]
    if not model:
        provider = _media_provider_config(console)
        if provider is None:
            return CommandResult.CONTINUE
        if selector is None:
            console.print(f"[yellow]{escape(media_module.NO_IMAGE_MODEL_MESSAGE)}[/yellow]")
            return CommandResult.CONTINUE
        if not _pick_media_model("image", provider, "", console, selector):
            return CommandResult.CONTINUE
        model = get_media_model(provider.id, "image")
    size = options.get("size") or settings["size"]
    label = f"Generating {size} image with {settings['provider']}/{model}"
    try:
        result, elapsed = _run_media_call(
            console,
            label,
            lambda _update: media_module.generate_image(
                prompt,
                session=session,
                size=options.get("size"),
                model=options.get("model"),
            ),
        )
    except media_module.MediaError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        return CommandResult.CONTINUE
    except KeyboardInterrupt:
        console.print(
            "[yellow]Cancelled.[/yellow] [dim]A request already sent to the "
            "provider may still be billed.[/dim]"
        )
        return CommandResult.CONTINUE
    console.print(
        f"[green]Saved[/green] [cyan]{escape(_display_output(result.path, session))}"
        f"[/cyan] ({media_module.format_bytes(result.bytes)}, {elapsed:.0f}s)"
    )
    if result.revised_prompt:
        console.print(f"[dim]Revised prompt: {escape(result.revised_prompt)}[/dim]")
    note = media_module.attach_result(result, session)
    if note:
        console.print(f"[yellow]{escape(note)}[/yellow]")
    else:
        console.print("[dim]The image will be attached to your next message.[/dim]")
    return CommandResult.CONTINUE


def _video(
    arg: str,
    session: Session,
    console: Console,
    selector: CommandSelector | None = None,
) -> str:
    """Generate a short video, or resume a job that was still rendering."""
    words = arg.split(None, 1)
    if words and words[0].lower() == "model":
        _media_model("video", words[1] if len(words) > 1 else "", console, selector)
        return CommandResult.CONTINUE
    settings = get_media()
    if not settings["enabled"]:
        _media_disabled_hint(console)
        return CommandResult.CONTINUE

    resume_id = ""
    if words and words[0].lower() == "resume":
        resume_id = words[1].strip() if len(words) > 1 else ""
        if not resume_id:
            console.print("[yellow]Usage: /video resume <job-id>[/yellow]")
            return CommandResult.CONTINUE
        options: dict[str, str] = {}
        prompt = ""
    else:
        try:
            options, prompt = _split_media_options(arg, _VIDEO_OPTIONS)
        except ValueError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return CommandResult.CONTINUE
        if not prompt:
            video_model = settings["video_model"] or "none chosen"
            console.print(
                "[yellow]Usage: /video [--duration <s>] [--size <WxH|720p>] "
                "[--model <id>] [--image <path>] <prompt>[/yellow]\n"
                "[yellow]       /video resume <job-id>[/yellow]\n"
                f"[yellow]       /video model {escape('[list|refresh|search <term>|<id>]')}"
                "[/yellow]\n"
                f"[dim]Now: {escape(str(settings['provider']))}/{escape(video_model)}, "
                f"{settings['video_duration']}s. Video is billed per second and "
                "takes minutes to render. Example: /video a paper boat drifting "
                "down a rainy street[/dim]"
            )
            return CommandResult.CONTINUE

    first_frame: Path | None = None
    if options.get("image"):
        try:
            first_frame = resolve_for_read(
                options["image"],
                session.workspace_root,
                trusted=bool(getattr(session, "trusted_workspace", False)),
            )
        except PathError as exc:
            console.print(f"[red]{escape(str(exc))}[/red]")
            return CommandResult.CONTINUE
        if not first_frame.is_file():
            console.print(f"[red]File not found: {escape(options['image'])}[/red]")
            return CommandResult.CONTINUE

    duration: int | None = None
    if options.get("duration"):
        try:
            duration = int(options["duration"].rstrip("sS"))
        except ValueError:
            console.print("[red]--duration must be whole seconds, e.g. 8.[/red]")
            return CommandResult.CONTINUE

    # Fail on the cheap, local problems before announcing a long, paid job.
    if not resume_id and not (options.get("model") or settings["video_model"]):
        provider = _media_provider_config(console)
        if provider is None:
            return CommandResult.CONTINUE
        if selector is None or not _pick_media_model(
            "video", provider, "", console, selector
        ):
            if selector is None:
                console.print(
                    f"[yellow]{escape(media_module.NO_VIDEO_MODEL_MESSAGE)}[/yellow]"
                )
            return CommandResult.CONTINUE

    seen_job: list[str] = []

    def on_progress(update: Callable[[str], None]) -> media_module.ProgressCallback:
        def callback(tick: media_module.VideoProgress) -> None:
            if not seen_job:
                seen_job.append(tick.job_id)
                console.print(
                    f"[dim]Job {tick.job_id} submitted. Ctrl+C stops waiting; the "
                    "job keeps running and can be resumed with "
                    f"/video resume {tick.job_id}[/dim]"
                )
            detail = tick.status
            if tick.percent is not None:
                detail += f" {tick.percent}%"
            update(f"Rendering video ({detail}, {tick.elapsed:.0f}s)")

        return callback

    if resume_id:
        label = f"Resuming video job {resume_id}"
    else:
        model = options.get("model") or get_media_model(settings["provider"], "video")
        seconds = duration or settings["video_duration"]
        console.print(
            f"[dim]Requesting a video ({seconds}s) from {escape(str(settings['provider']))}/"
            f"{escape(model)}. It is billed per second and usually takes a "
            "few minutes.[/dim]"
        )
        label = "Submitting video job"
    try:
        result, elapsed = _run_media_call(
            console,
            label,
            lambda update: (
                media_module.resume_video(
                    resume_id, session=session, progress=on_progress(update)
                )
                if resume_id
                else media_module.generate_video(
                    prompt,
                    session=session,
                    model=options.get("model"),
                    duration=duration,
                    size=options.get("size"),
                    first_frame=first_frame,
                    progress=on_progress(update),
                )
            ),
        )
    except media_module.MediaError as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        return CommandResult.CONTINUE
    except KeyboardInterrupt:
        job = resume_id or (seen_job[0] if seen_job else "")
        if job:
            console.print(
                f"[yellow]Stopped waiting.[/yellow] Job [cyan]{escape(job)}[/cyan] "
                "may still be rendering (and billing) on the provider. Resume with "
                f"[cyan]/video resume {escape(job)}[/cyan]."
            )
        else:
            console.print("[yellow]Cancelled before a job was submitted.[/yellow]")
        return CommandResult.CONTINUE

    cost = f", ${result.cost:.2f}" if result.cost is not None else ""
    console.print(
        f"[green]Saved[/green] [cyan]{escape(_display_output(result.path, session))}"
        f"[/cyan] ({media_module.format_bytes(result.bytes)}{cost}, "
        f"{elapsed:.0f}s). [dim]Job {escape(result.job_id)}.[/dim]"
    )
    console.print("[dim]Open it with your system's video player.[/dim]")
    return CommandResult.CONTINUE


def _age(seconds: float) -> str:
    if seconds < 60:
        return "just now"
    if seconds < 3600:
        return f"{int(seconds // 60)} min ago"
    if seconds < 86400:
        return f"{int(seconds // 3600)} h ago"
    return f"{int(seconds // 86400)} d ago"


def _media_provider_label(provider: ProviderConfig, settings: dict[str, Any]) -> str:
    kinds = settings["models"].get(provider.id, {})
    image = kinds.get("image") or "none chosen"
    video = kinds.get("video") or "none chosen"
    return f"{provider.name} ({provider.id}) — image {image}, video {video}"


def _media_provider(
    arg: str, console: Console, selector: CommandSelector | None
) -> None:
    """``/media provider [id]``: show the providers or switch the media provider."""
    settings = get_media()
    provider_id = arg.strip()
    if not provider_id:
        if selector is not None:
            prompt = SelectionPrompt(
                title="Media provider",
                text=f"Current media provider: {settings['provider']}",
                options=tuple(
                    CommandOption(p.id, _media_provider_label(p, settings))
                    for p in list_provider_configs()
                ),
                selected=settings["provider"],
            )
            provider_id = _run_selector(selector, prompt) or ""
            if not provider_id:
                return
        else:
            table = Table(title="Media providers", show_header=True)
            table.add_column("id", style="cyan")
            table.add_column("image model")
            table.add_column("video model")
            for p in list_provider_configs():
                kinds = settings["models"].get(p.id, {})
                marker = " (current)" if p.id == settings["provider"] else ""
                table.add_row(
                    escape(p.id + marker),
                    escape(kinds.get("image") or "—"),
                    escape(kinds.get("video") or "—"),
                )
            console.print(table)
            return
    try:
        provider = get_provider_config(provider_id)
        set_media(provider=provider.id)
    except (ValueError, KeyError) as exc:
        console.print(f"[red]{escape(str(exc))}[/red]")
        return
    console.print(f"Media provider set to [cyan]{escape(provider.id)}[/cyan].")
    for kind in MEDIA_KINDS:
        if get_media_model(provider.id, kind):
            continue
        if selector is not None:
            _pick_media_model(kind, provider, "", console, selector)
        else:
            console.print(
                f"[yellow]No {kind} model chosen for {escape(provider.name)} — "
                f"choose one with /{kind} model.[/yellow]"
            )


def _media(
    arg: str,
    session: Session,
    console: Console,
    selector: CommandSelector | None = None,
) -> str:
    """Show media readiness and recently generated files, or choose the provider."""
    words = arg.split()
    if words and words[0].lower() == "provider":
        _media_provider(" ".join(words[1:]), console, selector)
        return CommandResult.CONTINUE
    usage = "[yellow]Usage: /media \\[list \\[count]|provider \\[id]][/yellow]"
    if words and words[0].lower() not in {"list", "ls", "show", "status", "recent"}:
        console.print(usage)
        return CommandResult.CONTINUE
    limit = 10
    if len(words) > 1:
        try:
            limit = max(1, min(int(words[1]), 100))
        except ValueError:
            console.print(usage)
            return CommandResult.CONTINUE

    settings = get_media()
    _print_media_status(console)
    ok, bad = escape(glyph("check")), escape(glyph("cross"))
    if not settings["enabled"]:
        # One line, not one per kind: nothing else matters until it is enabled.
        console.print(
            f"  [red]{bad}[/red] Disabled. Enable image and video generation with "
            "/config media enable on"
        )
    else:
        for title, video in (("Images", False), ("Video", True)):
            problems = media_module.readiness(video=video)
            if problems:
                console.print(f"  [red]{bad}[/red] {title}: {escape(problems[0])}")
            else:
                console.print(f"  [green]{ok}[/green] {title}: ready")

    outputs = media_module.list_outputs(session, limit)
    directory = settings["output_dir"]
    if not outputs:
        console.print(f"[dim]No generated media in {escape(directory)} yet.[/dim]")
        return CommandResult.CONTINUE
    console.print(f"Recent in [cyan]{escape(directory)}[/cyan]:")
    now = time.time()
    for index, path in enumerate(outputs, start=1):
        try:
            stat = path.stat()
        except OSError:
            continue
        console.print(
            f"  {index:>2}. {escape(_display_output(path, session))} "
            f"[dim]({media_module.format_bytes(stat.st_size)}, "
            f"{_age(max(0.0, now - stat.st_mtime))})[/dim]"
        )
    console.print(
        "[dim]Reference an image in a prompt with @<path> to attach it again.[/dim]"
    )
    return CommandResult.CONTINUE


def _goal(arg: str, session: Session, console: Console) -> str:
    """Show, set, pause, resume or clear the session goal (see kiwimatecoder.goal).

    Setting or resuming a goal only marks it due; the REPL runs the rounds once
    this command returns.
    """
    try:
        command = goal_module.parse_goal_command(arg)
    except ValueError as exc:
        console.print(f"[yellow]{escape(str(exc))}[/yellow]")
        return CommandResult.CONTINUE

    goal = session.goal
    if command.verb == "show":
        _print_goal(goal, console)
    elif command.verb == "set":
        session.goal = goal_module.new_goal(command.objective, command.max_rounds)
        console.print(
            f"[green]Goal set[/green] (up to {session.goal.max_rounds} rounds): "
            f"{escape(session.goal.objective)}"
        )
        console.print(
            "[dim]Ctrl-C stops it. Permission prompts still apply; /mode auto-accept "
            "lets it run unattended.[/dim]"
        )
    elif command.verb == "pause":
        if goal is None or goal.status != goal_module.ACTIVE:
            console.print("[yellow]No running goal to pause.[/yellow]")
        else:
            # Not due means a round is in progress, which finishes before the pause.
            running = not goal.due
            goal_module.pause(goal, "paused by you")
            console.print(
                "[yellow]Goal will pause after the current round.[/yellow]"
                if running
                else "[yellow]Goal paused.[/yellow]"
            )
            console.print("[dim]/goal resume continues it.[/dim]")
    elif command.verb == "resume":
        if goal is None:
            console.print("[yellow]No goal to resume. Set one with /goal <objective>.[/yellow]")
        elif goal.status == goal_module.ACHIEVED:
            console.print(
                "[dim]That goal is already achieved. Set a new one with /goal <objective>.[/dim]"
            )
        elif goal.status == goal_module.ACTIVE:
            console.print("[dim]The goal is already running.[/dim]")
        else:
            goal_module.resume(goal)
            console.print(f"[green]Resuming goal[/green] (up to {goal.max_rounds} more rounds).")
    elif command.verb == "clear":
        if goal is None:
            console.print("[dim]No goal to clear.[/dim]")
        else:
            session.goal = None
            console.print("[dim]Goal cleared.[/dim]")
    return CommandResult.CONTINUE


def _print_goal(goal: goal_module.Goal | None, console: Console) -> None:
    if goal is None:
        console.print("[dim]No goal set. Start one with /goal <objective>.[/dim]")
        return
    detail = f"{goal.status}, round {goal.rounds} of {goal.max_rounds}"
    if not goal.rounds:
        detail = f"{goal.status}, up to {goal.max_rounds} rounds"
    console.print(f"[bold]Goal:[/bold] {escape(goal.objective)}")
    console.print(f"Status: {escape(detail)}")
    if goal.progress:
        console.print(f"Last progress: {escape(goal.progress)}")
    labels = {
        goal_module.ACHIEVED: "Result",
        goal_module.BLOCKED: "Needs",
        goal_module.PAUSED: "Why",
    }
    if goal.outcome and goal.status in labels:
        console.print(f"{labels[goal.status]}: {escape(goal.outcome)}")
    hints = {
        goal_module.ACTIVE: "Running. /goal pause stops it after this round.",
        goal_module.PAUSED: "/goal resume continues it. /goal clear drops it.",
        goal_module.BLOCKED: "Answer the question above, then /goal resume.",
        goal_module.ACHIEVED: "Done. Set a new goal with /goal <objective>.",
    }
    console.print(f"[dim]{hints[goal.status]}[/dim]")


_COMMANDS: dict[str, Callable[[str, Session, Console], str]] = {
    "help": _help,
    "exit": _exit,
    "quit": _exit,
    "clear": _clear,
    "image": _image,
    "video": _video,
    "media": _media,
    "model": _model,
    "provider": _provider,
    "mode": _mode,
    "effort": _effort,
    "dry-run": _dry_run,
    "dryrun": _dry_run,
    "tools": _tools,
    "files": _files,
    "context": _context,
    "ctx": _context,
    "config": _config,
    "cost": _cost,
    "doctor": _doctor,
    "update": _update,
    "save": _save,
    "load": _load,
    "sessions": _sessions,
    "fork": _fork,
    "export": _export,
    "share": _share,
    "sync": _sync,
    "undo": _undo,
    "rewind": _undo,
    "checkpoints": _checkpoints,
    "todos": _todos,
    "goal": _goal,
    "memory": _memory,
    "compact": _compact,
    "index": _index,
    "templates": _templates,
    "mcp": _mcp,
    "lsp": _lsp,
    "jobs": _jobs,
}

# Commands whose handler also takes the interactive selector (see dispatch).
_SELECTOR_COMMANDS: dict[
    str, Callable[[str, Session, Console, CommandSelector | None], str]
] = {"image": _image, "video": _video, "media": _media}


def has_command(name: str) -> bool:
    """Whether ``name`` (with or without a leading slash) is registered."""
    return name.strip().lstrip("/").lower() in _COMMANDS


_BUILTIN_COMMANDS = frozenset(_COMMANDS)


def register_command(
    name: str,
    handler: Callable[[str, Session, Console], str],
    description: str = "",
) -> str:
    """Register a slash command dynamically and return its normalized name.

    Raises ``ValueError`` when the name is empty or already registered;
    built-in commands are protected so extensions cannot shadow core behavior.
    """
    key = name.strip().lstrip("/").lower()
    if not key:
        raise ValueError("Command name must be non-empty.")
    if key in _COMMANDS:
        raise ValueError(f"Command '/{key}' is already registered.")
    _COMMANDS[key] = handler
    _COMMAND_DESCRIPTIONS[key] = description or f"Custom command /{key}."
    return key


def unregister_command(name: str) -> bool:
    """Remove a dynamically registered command; built-ins are protected."""
    key = name.strip().lstrip("/").lower()
    if key not in _COMMANDS or key in _BUILTIN_COMMANDS:
        return False
    del _COMMANDS[key]
    _COMMAND_DESCRIPTIONS.pop(key, None)
    return True


_HELP_GROUPS = [
    (
        "help.group.session",
        [
            ("/help", "Show this help."),
            ("/exit, /quit", "Leave the session."),
            ("/clear", "Clear the conversation history."),
            ("/cost", "Show token usage for this session."),
            ("/doctor", "Run environment, config, and provider diagnostics."),
            (
                "/update [check|auto-check [on|off]|interval <hours>]",
                "Check for updates, update KiwiMateCoder, or toggle the "
                "periodic auto-check. Ctrl+U also updates.",
            ),
            ("/files", "List files changed this session."),
            ("/tools", "List available tools."),
            ("/save [name]", "Save the active session state."),
            ("/load <name>", "Load a previously saved session."),
            ("/sessions", "List all saved sessions."),
            ("/fork [name]", "Save an independent copy of this session."),
            ("/export [path]", "Export the conversation as Markdown."),
            (
                "/share [gist] [--include-tool-output]",
                "Write a redacted session bundle, or upload it as a secret gist.",
            ),
            (
                "/share import <path> [--name NAME]",
                "Import a share bundle as a saved session.",
            ),
            (
                "/sync [status|push|pull]",
                "Show or sync saved sessions across machines (opt-in).",
            ),
            ("/undo [count]", "Restore files changed by recent tool actions."),
            ("/checkpoints", "List captured file checkpoints."),
            ("/todos", "Show the agent's task list."),
            (
                "/goal [--rounds N] <objective> | pause | resume | clear",
                "Work toward an objective across rounds until the agent reports it "
                "achieved or blocked, or the round limit (default 10) is reached. "
                "Bare /goal shows the current goal.",
            ),
            (
                "/memory [list|add|add-user|clear]",
                "Show or edit persistent project and user memory.",
            ),
            (
                "/index [status|build|clear]",
                "Show, refresh, or delete the codebase index used by semantic "
                "search.",
            ),
            ("/compact [budget]", "Trim older history to fit a token budget."),
            ("/templates", "List custom prompt templates."),
            (
                "/jobs [list|show <id>|cancel <id>|tick|run <prompt>]",
                "List or manage detached background agent jobs (tick starts "
                "scheduled runs).",
            ),
        ],
    ),
    (
        "help.group.model",
        [
            (
                "/model [name|refresh|list|search <term>]",
                "Choose a model (the list is refreshed from the provider), "
                "set one by name, refresh the list, or search the full "
                "catalog by name. The choice is remembered for the next session.",
            ),
            (
                "/provider [id]",
                "Choose a failover roster (checklist), or replace it with one provider by id.",
            ),
            (
                "/mode [ask|auto-accept|plan]",
                "Choose or directly set the permission mode.",
            ),
            (
                "/effort [minimal|low|medium|high|default] [--save]",
                "Set the model's reasoning effort for this session; --save "
                "also makes it the saved default.",
            ),
            (
                "/dry-run [on|off|toggle]",
                "Preview mutating actions without running them.",
            ),
        ],
    ),
    (
        "help.group.context",
        [
            (
                "/context [list|add|remove|clear]",
                "Manage pinned files included with each turn.",
            ),
            (
                "/image [--size WxH] [--model id] <prompt>",
                "Generate an image with the configured media provider and "
                "attach it to your next message.",
            ),
            (
                "/image model [list|refresh|search <term>|<id>]",
                "Choose the image model (remembered per provider). A prompt "
                "starting with the word 'model' needs `--` first, e.g. "
                "`/image -- model train`.",
            ),
            (
                "/video [--duration s] [--size 720p] [--image path] <prompt>",
                "Generate a short video (billed per second; takes minutes). "
                "`/video resume <job-id>` fetches a job that was still rendering.",
            ),
            (
                "/video model [list|refresh|search <term>|<id>]",
                "Choose the video model (remembered per provider). A prompt "
                "starting with the word 'model' needs `--` first, e.g. "
                "`/video -- model railway`.",
            ),
            (
                "/media [list [count]|provider [id]]",
                "Show readiness and recent generated files, or choose the "
                "media provider.",
            ),
        ],
    ),
    (
        "help.group.configuration",
        [
            (
                "/config",
                "Show or change providers, API keys, chosen models, model "
                "filters, themes, output modes, and accessibility settings.",
            ),
            ("/config help", "List every /config command."),
            (
                "/mcp [list|reload]",
                "List configured MCP servers and their tools, or reconnect "
                "every server and re-register its tools.",
            ),
            (
                "/lsp [status|on|off|restart]",
                "Show or toggle language-server diagnostics and navigation "
                "(definitions, references).",
            ),
        ],
    ),
]

_COMMAND_DESCRIPTIONS = {
    "help": "Show available commands.",
    "exit": "Leave the session.",
    "quit": "Leave the session.",
    "clear": "Clear the conversation history.",
    "image": "Generate an image from a prompt and attach it.",
    "video": "Generate a short video from a prompt (or resume a job).",
    "media": "Show media generation readiness and recent files.",
    "model": "Choose a model, set one by name, refresh the list, or search.",
    "provider": "Choose a failover roster (checklist), or replace it with one provider by id.",
    "mode": "Choose or directly set the permission mode.",
    "effort": "Set the model's reasoning effort for this session, or save a default.",
    "dry-run": "Preview mutating actions without running them.",
    "dryrun": "Alias for /dry-run.",
    "tools": "List available tools.",
    "files": "List files changed this session.",
    "context": "Manage pinned files included with each turn.",
    "ctx": "Alias for /context.",
    "config": (
        "Show or change providers, API keys, chosen models, and model filters."
    ),
    "cost": "Show token usage for this session.",
    "doctor": "Run environment, config, and provider diagnostics.",
    "update": "Check for updates, update KiwiMateCoder, or configure auto-check.",
    "save": "Save the current session to disk.",
    "load": "Load a saved session from disk.",
    "sessions": "List all saved sessions.",
    "fork": "Save an independent copy of this session.",
    "export": "Export the conversation as Markdown.",
    "share": "Write or gist a redacted session bundle, or import one.",
    "sync": "Show or sync saved sessions across machines (opt-in).",
    "undo": "Restore files changed by recent tool actions.",
    "rewind": "Alias for /undo.",
    "checkpoints": "List captured file checkpoints.",
    "todos": "Show the agent's task list.",
    "goal": "Work toward an objective across rounds, or show, pause, resume, or clear it.",
    "memory": "Show or edit persistent project and user memory.",
    "compact": "Trim older history to fit a token budget.",
    "index": "Show, refresh, or delete the codebase index used by semantic search.",
    "templates": "List custom prompt templates.",
    "mcp": "List MCP servers and tools, or reconnect and re-register them.",
    "lsp": "Show or toggle language-server diagnostics and navigation.",
    "jobs": "List or manage background and scheduled agent jobs.",
}

_CONTEXT_ACTION_DESCRIPTIONS = {
    "list": "Show pinned context files.",
    "add": "Pin one or more files or globs.",
    "remove": "Unpin one or more files.",
    "clear": "Remove all pinned context files.",
}

_IMAGE_ACTION_DESCRIPTIONS = {
    "model": "Choose the image model (list, refresh, search, or an id).",
}

_VIDEO_ACTION_DESCRIPTIONS = {
    "resume": "Fetch a video job that was still rendering.",
    "model": "Choose the video model (list, refresh, search, or an id).",
}

_MEDIA_ACTION_DESCRIPTIONS = {
    "list": "Show readiness and recent generated files.",
    "provider": "Choose the media provider (shows each provider's image and video model).",
}

_MODEL_ACTION_DESCRIPTIONS = {
    "refresh": "Fetch the provider's newest models now.",
    "list": "Show the models currently offered.",
    "search": "Find models by name in the full catalog.",
}

_MODE_DESCRIPTIONS = {
    "ask": "Approve writes and shell commands.",
    "auto-accept": "Run writes and commands without prompting.",
    "plan": "Read-only planning mode.",
}

_EFFORT_DESCRIPTIONS = {
    "minimal": "Least reasoning, fastest replies.",
    "low": "A little reasoning.",
    "medium": "Balanced reasoning.",
    "high": "Most reasoning, slowest and most expensive.",
    "default": "Drop the session override (saved default or provider default).",
}

_GOAL_ACTION_DESCRIPTIONS = {
    "pause": "Stop the goal after the current round.",
    "resume": "Continue a paused or blocked goal.",
    "clear": "Drop the goal.",
}

_MEMORY_ACTION_DESCRIPTIONS = {
    "list": "Show project and user memory.",
    "add": "Append a fact to project memory.",
    "add-user": "Append a fact to user memory.",
    "clear": "Delete project or user memory.",
}

_INDEX_ACTION_DESCRIPTIONS = {
    "status": "Show indexed files, terms, size, and stale count.",
    "build": "Refresh the index incrementally.",
    "clear": "Delete the index for this workspace.",
}

_CONFIG_ACTION_DESCRIPTIONS = {
    "show": "Show active config.",
    "help": "Show /config usage.",
    "providers": "List or manage providers.",
    "provider": "List or manage providers.",
    "key": "Save, remove, or list API keys.",
    "keys": "Save, remove, or list API keys.",
    "use": "Persist and switch provider.",
    "model": "Choose or forget the model for a provider.",
    "models": "Refresh the model catalog or manage allow/deny filters.",
    "mode": "Set or reset the default permission mode.",
    "permissions": "List or remove tools approved with 'always'.",
    "commands": "Manage run_bash allow/deny regex rules.",
    "trust": "Allow or forbid reads outside the workspace root.",
    "verify": "Set the command run automatically after edits.",
    "budget": "Set or clear token/cost budget limits.",
    "subagents": "Configure the subagent task tool and its step limit.",
    "browser": "Configure optional Playwright browser automation.",
    "shell": "Configure the persistent shell and background job cap.",
    "remote": "Configure SSH/devcontainer command execution.",
    "sampling": "Show, set, or reset sampling parameters.",
    "web": "Set web fetch/search limits and local-address access.",
    "network": "Set proxy, CA bundle, and offline mode.",
    "vision": "Set image attachment size and count limits.",
    "media": "Configure image/video generation provider, models, size, and output.",
    "telemetry": "Configure opt-in local telemetry, debug logs, crash reports.",
    "style": "Show or set the output style.",
    "prompt": "Show, set, or clear a custom system prompt.",
    "profile": "Save, apply, or remove named configuration presets.",
    "profiles": "Save, apply, or remove named configuration presets.",
    "team": "Load a shared team policy overlay (global-only; no server).",
    "ui": "Set theme, color, output verbosity, ASCII mode, locale, keys, notifications, and spinners.",
    "cache": "Toggle prompt caching for native Anthropic providers.",
    "update": "Configure the periodic update check (auto-check, interval).",
}

_MCP_ACTION_DESCRIPTIONS = {
    "list": "Show configured servers, status, and registered tools.",
    "reload": "Reconnect every server and re-register its tools.",
}

_LSP_ACTION_DESCRIPTIONS = {
    "status": "Show LSP settings, available servers, and running clients.",
    "on": "Enable language-server diagnostics.",
    "off": "Disable LSP and stop running servers.",
    "restart": "Stop running servers and clear failures.",
}

_JOBS_ACTION_DESCRIPTIONS = {
    "list": "Show tracked background jobs.",
    "show": "Show one job's record and result.",
    "cancel": "Terminate a running job.",
    "tick": "Start scheduled jobs whose interval has elapsed.",
    "run": "Start a detached job in this workspace.",
}

_SHARE_ACTION_DESCRIPTIONS = {
    "gist": "Write a redacted bundle and upload it as a secret GitHub gist.",
    "import": "Import a share bundle as a saved session.",
}


def _selection_prompt(
    name: str, session: Session, console: Console | None = None
) -> SelectionPrompt | None:
    """Build the selector shown for choice-based commands without arguments.

    Opening ``/model`` is the moment the active provider is actually in use, so
    that branch refreshes the catalog from the provider (subject to the cache
    TTL) before offering it. ``console`` is optional so callers that only want
    the prompt can skip the reporting.
    """
    if name == "model":
        return model_selection_prompt(
            session.provider, session.model, console, title="Select model"
        )

    if name == "provider":
        providers = list_provider_configs()
        return SelectionPrompt(
            title="Select provider",
            text="Choose the provider to use for this session.",
            options=tuple(_provider_option(provider) for provider in providers),
            selected=session.provider_id,
        )

    if name == "mode":
        return SelectionPrompt(
            title="Select permission mode",
            text="Choose how KiwiMateCoder may use tools in this session.",
            options=tuple(
                CommandOption(value, f"{value} — {description}")
                for value, description in _MODE_DESCRIPTIONS.items()
            ),
            selected=session.mode.value,
        )

    if name == "effort":
        return SelectionPrompt(
            title="Select reasoning effort",
            text="Choose how much the model reasons before replying (this session).",
            options=tuple(
                CommandOption(value, f"{value} — {description}")
                for value, description in _EFFORT_DESCRIPTIONS.items()
            ),
            selected=session.reasoning_effort,
        )

    return None


def slash_command_completions(prefix: str = "") -> list[tuple[str, str]]:
    """Return slash command completions matching ``prefix`` without the slash."""
    normalized = prefix.lower()
    return [
        (f"/{name}", description)
        for name, description in _COMMAND_DESCRIPTIONS.items()
        if name.startswith(normalized)
    ]


def slash_argument_completions(
    command: str, prefix: str = "", session: Session | None = None
) -> list[tuple[str, str]]:
    """Return first-argument completions for slash commands that have them."""
    normalized = prefix.lower()
    command = command.lower()
    if command in {"context", "ctx"}:
        choices = _CONTEXT_ACTION_DESCRIPTIONS
    elif command == "image":
        choices = _IMAGE_ACTION_DESCRIPTIONS
    elif command == "video":
        choices = _VIDEO_ACTION_DESCRIPTIONS
    elif command == "media":
        choices = _MEDIA_ACTION_DESCRIPTIONS
    elif command == "mode":
        choices = _MODE_DESCRIPTIONS
    elif command == "effort":
        choices = _EFFORT_DESCRIPTIONS
    elif command == "memory":
        choices = _MEMORY_ACTION_DESCRIPTIONS
    elif command == "goal":
        choices = _GOAL_ACTION_DESCRIPTIONS
    elif command == "index":
        choices = _INDEX_ACTION_DESCRIPTIONS
    elif command == "model" and session is not None:
        # Completion runs on every keystroke, so this reads the cached catalog
        # only — refreshing from the provider happens in /model itself.
        choices = {
            **_MODEL_ACTION_DESCRIPTIONS,
            **{
                model: f"{session.provider_id} model"
                for model in list_visible_models(session.provider_id)
            },
        }
    elif command == "provider":
        choices = {p.id: p.name for p in list_provider_configs()}
    elif command == "config":
        choices = _CONFIG_ACTION_DESCRIPTIONS
    elif command == "mcp":
        choices = _MCP_ACTION_DESCRIPTIONS
    elif command == "lsp":
        choices = _LSP_ACTION_DESCRIPTIONS
    elif command == "jobs":
        choices = _JOBS_ACTION_DESCRIPTIONS
    elif command == "share":
        choices = _SHARE_ACTION_DESCRIPTIONS
    elif command == "sync":
        choices = _SYNC_ACTION_DESCRIPTIONS
    elif command == "load":
        choices = {
            s["name"]: f"{s['provider']}:{s['model']} ({s['messages']} msgs)"
            for s in list_saved_sessions()
        }
    else:
        return []
    return [
        (value, description)
        for value, description in choices.items()
        if value.startswith(normalized)
    ]

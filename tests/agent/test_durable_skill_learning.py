"""Prompt-contract/plumbing checks, not proof of a live model's learning behavior."""

from types import SimpleNamespace

from agent import prompt_builder as pb
from agent import system_prompt


def _assert_durable_lesson_contract(prompt):
    # Complete clauses matter: a successful report is not evidence of a reusable method.
    for clause in (
        "No change is a successful outcome",
        "A complex task, many tool calls, or a successful report alone does not justify a skill write",
        "one-off reports and task progress belong in task/project state, not skills",
        "If the unchanged skill already covers the next case, do not write",
        "If you failed to follow a correct skill, follow it rather than adding instructions",
        "Explicit user corrections remain eligible without repeated failures",
        "Preserve conditional triggers and the user's scope",
        "hardware, provider, project, authority, and lifecycle limits",
        "exact constants, labels, and thresholds when the decision depends on them",
        "Do not silently broaden a preference or prohibition",
        "Use the smallest in-place correction and preserve still-useful capability",
        "Do not create a reference file without a justified reusable lesson",
        "Do not expand another umbrella merely because the natural home is protected",
        "For executable procedural claims, use available source/evidence or an appropriate bounded safe check",
        "Do not present an unexecuted proposal as proven",
        "No mandatory benchmark, model call, reviewer, or checkpoint artifact is needed for every update",
    ):
        assert clause in prompt, clause
    for legacy in (
        "most sessions produce", "missed learning opportunity", "any one of these warrants action",
        "any one is enough", "HOW you update, not WHETHER", "do pick one",
        "Otherwise, act.", "should NOT be the default", "don't reach for that conclusion as a default",
        "When you work out a non-trivial workflow, record it", "After difficult/iterative tasks, offer to save",
    ):
        assert legacy not in prompt, legacy


def test_foreground_assembly_uses_evidence_first_learning(tmp_path, monkeypatch):
    # Real skills catalog + tool guidance assembly, without constructing a provider client.
    home = tmp_path / "home"
    skill = home / "skills" / "deploy" / "SKILL.md"
    skill.parent.mkdir(parents=True)
    skill.write_text("---\nname: deploy\ndescription: Use when deploying a service.\n---\nCheck authority.\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setenv("TERMINAL_CWD", str(tmp_path))
    agent = SimpleNamespace(
        valid_tool_names={"skill_manage", "skill_view", "skills_list", "memory"},
        platform="cli", _hermes_home=home, _memory_enabled=True, _user_profile_enabled=True,
    )
    guidance = system_prompt._tool_guidance_block(agent)
    assert guidance is not None
    prompt = guidance + system_prompt._skills_prompt(agent)
    assert "deploy: Use when deploying a service." in prompt
    assert "Prefer the smallest sufficient set" in prompt
    # Upstream v0.22.7 moved safety to the compaction handoff; do not re-bloat fresh prompts.
    from agent.context_compressor_tail import with_skill_safety_rule
    assert "## Skill Safety Rule" not in prompt
    summary, _, _ = with_skill_safety_rule("[SKILL_PRUNED: deploy]", [], [])
    assert "reload it with skill_view" in summary
    assert "'Nothing to save.' and stop" not in prompt  # Skip learning, not the user's task.
    _assert_durable_lesson_contract(prompt)


def test_both_skill_review_paths_deliver_contract_to_fork(monkeypatch):
    from agent import background_review as bg

    calls = []
    fork = SimpleNamespace(
        _memory_enabled=True, _user_profile_enabled=True, _session_messages=[],
        run_conversation=lambda **kwargs: calls.append(kwargs),
    )
    monkeypatch.setattr(bg, "build_cache_parity_fork", lambda *a, **kw: (fork, {}, False))
    monkeypatch.setattr(bg, "_track_review_fork", lambda *a, **kw: None)
    monkeypatch.setattr(bg, "_snapshot_review_usage", lambda *a: {})
    monkeypatch.setattr(bg, "_record_review_usage_to_parent", lambda *a, store=None: None)
    monkeypatch.setattr(bg, "_release_fork_clients", lambda *a: None)
    monkeypatch.setattr(bg, "_run_review_in_thread", lambda agent, snapshot, prompt, **kw: bg._run_review_fork(
        agent, snapshot, prompt, kw["task_cfg"], None, bg._ReviewForkState(), kw["review_memory"], kw["explicit"]
    ))
    from run_agent import AIAgent

    parent = object.__new__(AIAgent)  # Real class prompt bindings, no provider initialization.
    snapshot = [{"role": "user", "content": "The unchanged correct deployment skill covers this task."}]
    for review_memory in (False, True):
        target, selected = bg.spawn_background_review_thread(
            parent, snapshot, review_memory=review_memory, review_skills=True, task_cfg={},
        )
        target()
        delivered = calls[-1]
        assert delivered["conversation_history"] is snapshot
        assert delivered["user_message"].startswith(selected)
        _assert_durable_lesson_contract(delivered["user_message"])
        assert "call skill_view(name)" in selected  # Read-before-write guard is still taught.
        assert "Never delete a skill here" in selected
        assert ("TWO distinct stores" in selected) is review_memory
        assert ("memory and skill management tools" in delivered["user_message"]) is review_memory
    assert len(calls) == 2


def test_memory_only_review_is_byte_unchanged_and_has_no_learning_contract():
    import hashlib

    from agent import background_review as bg
    from run_agent import AIAgent

    _, prompt = bg.spawn_background_review_thread(
        object.__new__(AIAgent), [], review_memory=True, review_skills=False, task_cfg={},
    )
    # Explicit non-change boundary pinned to upstream v0.22.7 b200f5bc, not the older installed base.
    assert hashlib.sha256(prompt.encode()).hexdigest() == (
        "b5ceb4e4b14d61e4f27ce084b595813c32ced62cb431bc26067c6ec3096f03a2"
    )
    memory_only = system_prompt._tool_guidance_block(SimpleNamespace(valid_tool_names={"memory"}))
    assert memory_only == pb.build_memory_guidance(skill_manage_available=False)
    assert "Durable-lesson check" not in memory_only


def test_explicit_review_focus_preserves_decision_conditions_verbatim(monkeypatch):
    from agent import background_review as bg
    from run_agent import AIAgent

    calls = []
    monkeypatch.setattr(bg, "_run_review_in_thread", lambda *a, **kw: calls.append((a, kw)))
    focus = (
        "Only on GPU-X with provider P in project Q, before teardown and with owner approval: "
        "use label READY only when score >= 0.85; this is not a global ban."
    )
    for memory in (False, True):
        target, prompt = bg.spawn_background_review_thread(
            object.__new__(AIAgent), [], review_memory=memory, review_skills=True,
            focus=focus, explicit=True, task_cfg={},
        )
        target()
        assert prompt.endswith("focus — prioritize it over the general instructions above:\n" + focus)
        assert calls[-1][0][2] == prompt
        assert calls[-1][1]["explicit"] is True
        assert "Explicit user corrections remain eligible without repeated failures" in prompt

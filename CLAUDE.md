@AGENTS.md

# Claude Code notes

This file is loaded only by Claude Code so Claude-specific wiring never enters
Gemini or Codex contexts.

- Skills live canonically in `.agents/skills/` and are symlinked under
  `.claude/skills/` for Claude Code discovery (`.claude/skills/sgl-architect/SKILL.md`).
- Follow [SGL model routing](AGENTS.md#model-routing). GPT-6.3 Astra handles
  architecture passes and AR-10 reviews. For standalone Claude Code sessions
  without access to the planning or implementation models, follow
  `~/.claude/MODEL_ROUTING.md` for those roles.

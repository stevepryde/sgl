@AGENTS.md

# Claude Code notes

This file is loaded only by Claude Code so Claude-specific wiring never enters
Gemini or Codex contexts.

- Skills live canonically in `.agents/skills/` and are symlinked under
  `.claude/skills/` for Claude Code discovery (`.claude/skills/sgl-architect/SKILL.md`).
- SGL's primary workflow routes planning, architecture passes, and AR-10 reviews
  to Gemini 4 Carbon and implementation to Gemini 4 Neon via Antigravity / T3
  Code. When running directly inside a standalone Claude Code session where
  Gemini models are unavailable, follow `~/.claude/MODEL_ROUTING.md` for Claude
  planning vs implementation model selection.

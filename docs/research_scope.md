# Current research scope

The user clarified the objective on 2026-12-01: build a collaboration benchmark,
diagnose why unmodified pretrained VLMs fail, and improve performance without
training model weights. The current analyzed model is the original Qwen27B.

- Develop plausible tasks, sufficient public observations, reactive simulated
  human policies and interpretable evaluation/diagnostics.
- Analyze original VLM behavior. Distinguish observation, state tracking,
  memory, planning, partner response and recovery hypotheses.
- Compare inference-time observation, memory, planning and feedback methods.
  Keep evaluator GT and the human future out of the actor input. Report added
  inference cost and change one factor at a time.
- Do not start SFT, RL, LoRA or new learned action-head training unless the
  user explicitly changes this scope again. Prior authorization to train does
  not override this newer instruction.
- Existing learned-head experiments are preserved exploratory history. Do not
  use their failures as evidence about the original Qwen27B, or their successes
  as the current research's non-training improvement result.
- Only Qwen27B has been analyzed here so far. Claims about modern VLMs generally
  require more models and conditions. These custom Habitat tasks are not the
  official PARTNR-wide score or a real-participant study.

The current presentation entry point is
[the Korean summary](class_presentation_summary.ko.md). The 30-minute automation
was explicitly turned off; do not recreate it without a new user request.

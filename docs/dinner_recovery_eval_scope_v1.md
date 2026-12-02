# Recovery comparison: policy03 is training-excluded development evaluation

This scope note was written after the recovery supervisor was launched, before
the new head was trained or evaluated. It changes no task, sample, generation,
optimizer setting or evaluation case in the frozen recovery plan.

Policy03 remains absent from the recovery training dataset and optimizer.
However, its earlier failed episode has been inspected and helped motivate
the recovery question. It is therefore a reused development example, not an
untouched test policy for a generalization claim. In the prospective plan,
"heldout authored example" means excluded from supervised training targets.

The comparison asks whether this one matched replacement-data intervention
changes behavior on two recorded development conditions. A positive result
would still need additional, independently reserved human policies before
claiming generalization. No policy03 teacher labels are added to training,
and no checkpoint or hyperparameter is selected using its new outcome.

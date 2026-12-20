"""Run the same switch points in a downstream evaluator's ordinary forward."""

from contextlib import ExitStack, contextmanager

from onset_design import ALL, conditions


def all_conditions():
    yield from conditions()
    # Added after seeing the difference between two adjacent switch points.
    yield "without_5", tuple(i for i in ALL if i != 5), None


@contextmanager
def rope_condition(backbone, checkpoint, condition):
    """Use 'normal', 'off', 'from_5', 'from_6' or any key in onset_design.py.

    Keep the downstream loader, output tap, head and metrics under the caller's
    control. Use eval mode and eager FP32 inference, as in rb7_eval.routing.
    """
    from rb7_eval import _early_off, routing

    choices = {key: (active, mode) for key, active, mode in all_conditions()}
    if condition not in choices:
        raise ValueError(f"Unknown RoPE condition: {condition}")
    active, mode = choices[condition]
    arm = "clean" if mode is None else (mode.removeprefix("keep_") or "none")
    with ExitStack() as stack:
        stack.enter_context(routing(backbone, checkpoint, arm, window="intact"))
        for i, block in enumerate(backbone.blocks):
            if i not in active:
                stack.enter_context(
                    block.register_forward_pre_hook(_early_off, with_kwargs=True)
                )
        yield backbone

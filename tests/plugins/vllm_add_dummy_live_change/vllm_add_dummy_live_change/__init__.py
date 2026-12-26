# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import time

from vllm.plugins.live_changes import LiveChangeNotApplied, register_live_change


def _report_core(engine_core, value):
    """Return `value` and what the change finds in its engine core."""
    scheduler = engine_core.scheduler
    return {
        "value": value,
        "pause_state": scheduler.pause_state.name,
        "steps_in_flight": len(engine_core.batch_queue or ()),
        "running_requests": len(scheduler.running),
    }


def _fail_on_rank(engine_core, rank, engine_is_as_it_was):
    """Raise on the engine core `rank`, after the others have applied."""
    if engine_core.engine_index != rank:
        return "applied"
    time.sleep(0.5)
    error = LiveChangeNotApplied if engine_is_as_it_was else ValueError
    raise error("planted failure")


def _fail_next_pause(engine_core):
    finish_pause = engine_core._finish_pause

    def fail(*args):
        engine_core._finish_pause = finish_pause
        raise RuntimeError("planted pause failure")

    engine_core._finish_pause = fail


def _interrupt_waiting_change(engine_core, method, kwargs):
    """Call `method` of the engine core while a pausing change waits for the step
    in flight. Return whether the change waited."""
    change = engine_core.interrupted_change = engine_core.run_paused(lambda: None)
    waited = not change.done()
    getattr(engine_core, method)(**kwargs)
    return waited


def _interrupted_change(engine_core):
    """The status of the interrupted change, or None while it still waits."""
    change = engine_core.interrupted_change
    return change.result().status if change.done() else None


def register():
    register_live_change("report_core", _report_core, pause=True)
    register_live_change("fail_on_rank", _fail_on_rank, pause=True)
    register_live_change("fail_next_pause", _fail_next_pause)
    register_live_change("interrupt_waiting_change", _interrupt_waiting_change)
    register_live_change("interrupted_change", _interrupted_change)

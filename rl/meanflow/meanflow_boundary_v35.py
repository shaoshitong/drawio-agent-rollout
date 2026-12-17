"""Keep textual tags inside reasoning distinct from an actual end-of-thought token."""

from meanflow_limits_v25 import exact_period
from meanflow_limits_v28 import thinking_drift

MARKER = "</think>"
DISPLAY = "&lt;/think&gt;"
END_ID = 248069


def check_end(tok, eid):
    if eid != END_ID or tok.convert_tokens_to_ids(MARKER) != eid:
        raise ValueError("Unknown closing token")


def stage_view(text, has_boundary, tokenizer, tokens):
    # Only the view passed to the legacy critic/detectors is adapted. Training,
    # action storage and forced continuation always use the unmodified token IDs.
    if not has_boundary:
        return text.replace(MARKER, DISPLAY)
    count = text.count(MARKER)
    if count == 1:
        return text
    if count == 0:
        raise ValueError("The recorded close token is missing from the decoded output")
    idx = tokens.index(END_ID)
    prefix = tokenizer.decode(tokens[:idx], skip_special_tokens=False, clean_up_tokenization_spaces=False)
    n = prefix.count(MARKER)
    if n >= count:
        raise ValueError("No unambiguous end of thought")
    return text.replace(MARKER, DISPLAY, n)


def event(core, tokenizer, tokens, chunks, canvas, stage, closed):
    text = "".join(chunks)
    if stage == 1 and not closed:
        view = text.replace(MARKER, DISPLAY)
        flag, reason = core.detect_stage1_think_loop(view)
        if not flag:
            p = exact_period(view)
            if p:
                return "think_loop_abort", f"think_exact_{p}"
            if thinking_drift(view, canvas):
                return "think_loop_abort", "think_coord_drift"
        return ("think_loop_abort" if flag else ""), reason
    if stage == 1:
        if MARKER not in text:
            return "", ""
        text = stage_view(text, True, tokenizer, tokens).split(MARKER, 1)[1]
    flag, reason = core.detect_stage2_ir_loop(text, canvas)
    return ("ir_loop_abort" if flag else ""), reason

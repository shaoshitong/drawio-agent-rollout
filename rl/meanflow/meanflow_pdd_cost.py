"""Charge only surplus thought and body tokens under the active V3.1 policy."""

import meanflow_pdd_reference as reference


def settings(name):
    assert name == "v31_c6"
    return reference.policy()


def assign_costs(group, name):
    cfg = settings(name)
    for r in group:
        r.update(
            extra_penalty=0.0,
            length_cost=0.0,
            length_target=cfg["length_target"],
            peer_count=0,
            peer_median=None,
        )
    for r in group:
        for key in reference.FIELDS:
            r.pop(key, None)
    if name in reference.CREDIT:
        reference.assign(group)
        return

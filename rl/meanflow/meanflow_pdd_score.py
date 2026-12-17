"""Provenance for the V3.1 training bridge. Bind these fields into each handoff."""

import meanflow_component as component
from meanflow_pdd_cost import settings
from meanflow_score_config import source_manifest

COMMIT = source_manifest()["code"]
VERSION = "V3.1"


def details(profile):
    assert profile in component.PROFILES
    assert profile == "v31_c6"
    cfg = settings(profile)
    cfg.update(
        thought_slope=0.75,
        node_iou_beta=0.0,
        parent="D5",
        unmatched_advantage="pure surplus -owner_cost/(1+E+R), before body excess; split label and geometry",
        lambda_v3=0.6,
        renorm=True,
        syntax=0.75,
        coverage=0.0,
        scoring="Z(G)+0.6*Z(q), raw std floor 0.01, mixed std floor 1, assignment maximizes G",
        std_floor=0.01,
        mixed_floor=1.0,
        failed_group="verified syntax, structural, fence, geometry, background and crop locations, sampled bytes only",
        pictures_diagnostic_only=True,
        peer_quality="B4 criteria unchanged",
        thought_tail="0.25*log2(max(1,excess/8192)) over excess sampled thought only, before 0.2 and M",
        thought_tail_weight=0.25,
        thought_tail_window=8192,
        engine="native layers, width and height of input, grayscale AA",
        units="V3.1 before trajectory normalization",
        legacy_fields="r_recall,r_style,r_box,r_label,r_picture and stored sampling diagnostics",
    )
    return dict(reward_version=VERSION, reward_commit=COMMIT, local_credit=cfg)


def validate(manifest, profile):
    assert all(manifest.get(k) == v for k, v in details(profile).items())

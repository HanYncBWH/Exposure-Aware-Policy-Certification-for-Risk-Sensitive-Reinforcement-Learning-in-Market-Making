"""Capability matrix and layer-ablation definitions used by the paper benchmark."""

from __future__ import annotations

THREE_LAYER_CAPABILITY_ROWS = [
    {
        "system_level": "Public ABIDES-Gym tasks",
        "custom_bilateral_quotes": "Extensible, but not a ready-made public task",
        "standard_mm_interface": "Not provided by the common task contract",
        "complete_economic_accounting": "Task-specific",
        "event_lineage": "Task-specific instrumentation",
        "continuation_service": "Generic Gym interruption/resumption",
    },
    {
        "system_level": "Raw ABIDES + custom MM adapter",
        "custom_bilateral_quotes": "Available through custom messages/agent code",
        "standard_mm_interface": "Researcher-defined",
        "complete_economic_accounting": "Researcher-defined",
        "event_lineage": "Researcher-defined",
        "continuation_service": "Normally full replay unless custom-built",
    },
    {
        "system_level": "ABIDES-FKMM",
        "custom_bilateral_quotes": "Built-in executable action contract",
        "standard_mm_interface": "Versioned and checked",
        "complete_economic_accounting": "Built-in and reconstructable",
        "event_lineage": "Canonical decision/order/fill/metric lineage",
        "continuation_service": "Checkpoint/cache with equivalence gate and replay fallback",
    },
]

CONTRACT_COMPLETENESS_ROWS = [
    ("Bilateral order execution", "Available", "Checked"),
    ("Stable action-map version", "Not standardized", "Checked"),
    ("Decision-time action provenance", "Custom instrumentation", "Checked"),
    ("Maker/taker alignment", "Custom instrumentation", "Checked"),
    ("Fee/rebate reconstruction", "Not provided by common contract", "Checked"),
    ("Terminal close-out", "Researcher-defined", "Checked"),
    ("Event-to-run PnL closure", "Not provided by common contract", "Checked"),
    ("Restore equivalence", "Not provided by common contract", "Checked"),
    ("Cache semantic isolation", "Not provided by common contract", "Checked"),
    ("Manifest/hash verification", "Not provided by common contract", "Checked"),
]

LAYER_ABLATION_ROWS = [
    ("Canonical ledger", "Decision-to-order-to-fill reconstruction and cross-level closure"),
    ("Liquidity-role alignment", "Role-exclusive maker rebate and taker-fee attribution"),
    ("Terminal handler", "One-time residual inventory close-out guarantee"),
    ("Snapshot equivalence gate", "Evidence that restored continuation matches declared state surface"),
    ("Configuration namespace", "Semantic isolation of cached transitions across configurations"),
    ("Artifact validator", "Frozen schema, row-count, command, and hash integrity evidence"),
]

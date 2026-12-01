# Method selection

No development value passed the frozen real-ranking/regret gate; stop hybrid tuning, preserve P0. Held-out remains a fixed negative/mechanism comparison.

{
  "options": {
    "weight": 0.0,
    "kappa": 0.0,
    "eta": 0.0,
    "fusion": "original",
    "final_value": false,
    "id": "P0",
    "reliable": false,
    "decision": "No development value passes preregistered reliability AND regret gate; preserve Physical MPPI"
  },
  "reason": "No development value passed the frozen real-ranking/regret gate; stop hybrid tuning, preserve P0. Held-out remains a fixed negative/mechanism comparison.",
  "checkpoint_sha256": "4d0f1d43749794d1d1c28533309cbe75bc3712d25a92936ca7b477c30014810a",
  "profile_sha256": "f92bd8029b13339289b9f0861a8a324cd7c4690da1cdce5f0f9c12237e7a0458",
  "development_maps": [
    7148167,
    7168158,
    7153627,
    7147714,
    7132276,
    7165503,
    7143905,
    7171963,
    7191239,
    7191203,
    7150715,
    7180167,
    7190584,
    7100493,
    7146164,
    7138536,
    7159097,
    7189989,
    7180384,
    7143618
  ],
  "validation_maps": [
    7257397,
    7271393,
    7284302,
    7250659,
    7236688,
    7289477,
    7208384,
    7253220,
    7216318,
    7270690,
    7204148,
    7283548,
    7284094,
    7294643,
    7239459,
    7295420,
    7299326,
    7222704,
    7206047,
    7284972,
    7258296,
    7234448,
    7224335,
    7239054,
    7241235,
    7285411,
    7280739,
    7219323,
    7235742,
    7218918
  ],
  "no_heldout_outcomes_seen_before_lock": true,
  "selected_options_sha256": "b3675305ffc77fe23869d5368b35a123d53c6d316854fe2c4c9e95e2bec63276"
}

P0/P1/P2 fixed controls are retained. H3/H4 are not promoted without execution-error-derived physical admission tolerances. Final value remains opt-in and disabled in the selected method unless justified. No held-out tuning.

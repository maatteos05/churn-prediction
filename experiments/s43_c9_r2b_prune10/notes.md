# s43_c9_r2b_prune10

colsample 0.9 + rhythm2b without its 10 lowest-gain or duplicate features (zero-use counts, hours_since_last_seen = days_since_last_seen, raw 20-day counts). Screen, fixed before the run: goes to the full tier if the Nov-10 AUC change vs s37_c9_rhythm2b is > 0 and at least 3 of the 4 mean changes are > 0. Caveat: chosen from s37's own importances.

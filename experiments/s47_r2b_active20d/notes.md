# s47_r2b_active20d

colsample 0.9 + rhythm2b, trained only on rows with >= 1 session in the 20 days before the snapshot (pre-cutoff information; inactive users rarely cancel and test users are more active). Evaluated rows unchanged. Screen, fixed before the run: goes to the full tier if the Nov-10 AUC change vs s37_c9_rhythm2b is > 0 and at least 3 of the 4 mean changes are > 0.

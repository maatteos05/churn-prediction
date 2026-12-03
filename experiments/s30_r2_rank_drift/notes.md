# s30_r2_rank_drift

Shallow + rhythm + rhythm2 with the 10 history-length-dependent features replaced by their percentile rank within each snapshot (test among test users). Screen, fixed before the run: goes to the full tier if the Nov-10 AUC change vs s20_sh_rhythm2 is > 0 and at least 3 of the 4 mean changes are > 0. Caveat: forward validation cannot see test-specific population shifts, so the public LB matters more than usual for this idea.

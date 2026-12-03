# s44_r2b_patience200

colsample 0.9 + rhythm2b, early-stopping patience 200 instead of 75 (rounds chosen on one inner split varied 259-684 across folds; a longer patience gives a steadier choice). Screen, fixed before the run: goes to the full tier if the Nov-10 AUC change vs s37_c9_rhythm2b is > 0 and at least 3 of the 4 mean changes are > 0.

"""Symbols of P2-consolidate/notation.md (r03), under the code names that table fixes.

Nothing here is tuned at P3; a change is a design revision.
"""
HEADS = ("ERM", "GRL")                                # material, never ranked
HIDDEN_WIDTH = 64
N_EPOCHS = 30
BATCH_SIZE = 128
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 1e-4                                   # omega, fixed (v1 settings, never tuned)
LAMBDA_ADV = 0.2                                      # LAMBDA_ADV, fixed
TONES = ("I", "II", "III", "IV", "V", "VI", "NA")     # TONES; NA = missing
RELEASED_TONES = TONES[:6]
POSITIVE_DIAGNOSES = ("BCC", "SCC", "MEL")            # class +
NEGATIVE_DIAGNOSES = ("ACK", "NEV", "SEK")            # class -
MEASURES = ("Se", "Sp")
N_FOLDS = 5
N_REPETITIONS = 10                                    # R_F
PARTITION_SEEDS = tuple(range(9601, 9611))            # R_F set
TRAIN_SEEDS = tuple(range(9621, 9641))                # S_F
N_SEEDS = 20
BOOT_SEED_BASE = 960000                               # draw b in 1..2000 uses seed 960000 + b (960001-962000)
N_PATIENT_BOOT = 2000                                 # patient-cluster bootstrap draws (h_pat, restricted intervals)
N_IMAGE_BOOT = 2000                                   # image bootstrap draws (naive intervals)
N_TWO_STAGE_BOOT = 1000                               # B_F
PILOT_PARTITION_SEEDS = (9650, 9651, 9652)            # P3 (D-006): inside the declared pilot range 9650-9670
PILOT_TRAIN_SEEDS = tuple(range(9651, 9671))          # declared at P2
THRESHOLD = 0.5                                       # tau
ALPHA = 0.05
DECISION_WIDTH = 0.30                                 # w
SEED_SHARE_MAX = 0.25                                 # r*
MIN_ROBUST_DISAGREE_SHARE = 0.8                       # m_D = 8 of R_F = 10: ceil(0.8 R)
MAX_AGREE_SHARE = 0.2                                 # REFUTED: every D_c <= 2 of 10: floor(0.2 R)
# Revision 03 (D-009, the user's decision on OB-32, option A): H1 decides on the comparisons whose restricted
# conclusion the data can move -- types I and III against the reference II (both heads, Se and Sp: 8 of the 20).
# The other 12 (types IV-VI) are a descriptive table calibrated against a no-tone-effect null. The label rule that
# must reproduce this set (both strata's best-case simultaneous width < w) is checked by scripts/aggregate.py.
DECISIONAL_TONES = ("I", "III")
DECISIONAL_REFERENCE = "II"
Z975 = 1.959963984540054
# purpose codes for the bootstrap seed sequences (draw b of purpose k in repetition r:
# np.random.SeedSequence([BOOT_SEED_BASE + b, r, k]))
PURPOSE = {"patient": 1, "two_stage": 2, "image": 3, "restricted": 4, "nested_outer": 5, "nested_inner": 6,
           "cc": 7}                                   # 7: revision 06 arm CC (joint stratum-wise patient draws)
# Revision 05 (D-015, the user's decision after the revision-04 rule audit): H1 counts a disagreement only in a
# repetition where the comparison is a supported comparison (restricted side estimable); a cell is evaluable for H1
# only if some decisional comparison is supported in >= m_D repetitions AND the no-tone-effect null, now 20
# within-class permutations per repetition (rng = default_rng([repetition seed, NULL_PERM_STREAM, p]), p = 1..20),
# gives every decisional comparison a mean supported-disagreement count <= the agreement ceiling.
N_NULL_PERMS = 20
NULL_PERM_STREAM = 2
# Revision 06 (D-024/D-025): six cells re-fitted on fresh repetitions; restricted level by the family-size rule
# (1 - ALPHA / k, k = comparisons with both endpoints supported); decisional set per source (label rule must agree);
# declared readings CC, BC, declared family, per seed (non-decisional).
CELLS_R06 = ("pad-resnet", "pad-monet", "hiba-resnet", "hiba-monet", "midas-resnet", "midas-monet")
PARTITION_SEEDS_R06 = tuple(range(9701, 9711))
TRAIN_SEEDS_R06 = tuple(range(9721, 9741))
PILOT_PARTITION_SEEDS_R06 = tuple(range(9750, 9760))
PILOT_TRAIN_SEEDS_R06 = tuple(range(9751, 9771))
DECISIONAL_BY_SOURCE = {"pad": (("I", "III"), ("Se", "Sp")),
                        "hiba": (("I", "III"), ("Se", "Sp")),
                        "midas": (("I", "III", "IV"), ("Sp",))}
CC_MIN_PATIENTS = 2                                   # arm CC: studentisation needs >= 2 cells per stratum

"""
data.py - makes simulated (fake) data for the kidney exchange demo.

All data here is SIMULATED. No real patients. Educational demo only.
"""

import numpy as np
import pandas as pd


# Blood types and how common they are.
# These frequencies are APPROXIMATE (roughly like many real populations).
BLOOD_TYPES = ["O", "A", "B", "AB"]
BLOOD_FREQS = [0.45, 0.40, 0.11, 0.04]

# PRA = how sensitive the patient's immune system is.
# High PRA = the body rejects most donors = harder to match.
PRA_LEVELS = ["low", "medium", "high"]
PRA_FREQS = [0.60, 0.25, 0.15]
PRA_TO_NUMBER = {"low": 0, "medium": 1, "high": 2}

# Chance that a patient's immune system attacks a (blood-compatible) donor's kidney.
# This is called a "positive crossmatch" (tissue incompatibility).
# High PRA patients react to most donors. These numbers are APPROXIMATE.
CROSSMATCH_POSITIVE_CHANCE = {"low": 0.05, "medium": 0.45, "high": 0.90}

# HLA = tissue markers on cells. Each person has 2 markers at each of 3 places (A, B, DR) = 6 markers.
# Real life has hundreds of possible markers. We use a SMALL, SIMPLIFIED list of 6 per place.
HLA_OPTIONS = {
    "A": ["A1", "A2", "A3", "A11", "A24", "A26"],
    "B": ["B7", "B8", "B35", "B44", "B51", "B57"],
    "DR": ["DR1", "DR3", "DR4", "DR7", "DR11", "DR15"],
}


# Returns True if a donor with blood type `donor` can give to a patient with blood type `patient`.
# Standard ABO rules: O gives to everyone, AB receives from everyone,
# A gives to A and AB, B gives to B and AB.
def blood_compatible(donor, patient):
    if donor == "O":
        return True
    if patient == "AB":
        return True
    return donor == patient


# Makes a random HLA type for one person, as text like "A2 A24 B7 B44 DR4 DR15".
def random_hla(rng):
    markers = []
    for place in ["A", "B", "DR"]:
        two = rng.choice(HLA_OPTIONS[place], size=2, replace=False)  # 2 different markers
        markers.extend(two)
    return " ".join(str(m) for m in markers)


# HLA mismatch = how many of the donor's 6 markers the patient does NOT have (0 to 6).
# 0 = perfect tissue match. 6 = no markers shared. More mismatch = higher rejection risk.
def hla_mismatch(donor_hla, patient_hla):
    patient_markers = set(patient_hla.split())
    return sum(1 for marker in donor_hla.split() if marker not in patient_markers)


# THE HIDDEN RULE: the TRUE chance that a transplant succeeds.
# The ML model never sees this formula. It must learn it from past results.
# We use it only (1) to make the history and (2) to test choices fairly later.
#   same blood group -> a little better
#   bigger age gap   -> worse
#   older donor      -> worse
#   higher PRA       -> much worse
#   more HLA mismatch -> worse
def true_success_chance(same_blood_group, age_gap, donor_age, patient_pra_level, hla_mismatch_count):
    score = (2.3
             + 0.5 * same_blood_group
             - 0.04 * age_gap
             - 0.02 * (donor_age - 40)
             - 0.8 * patient_pra_level
             - 0.2 * hla_mismatch_count)
    # Turn the score into a chance between 0 and 1 (the "sigmoid" function).
    return 1 / (1 + np.exp(-score))


# Makes a table of patient-donor pairs. Every pair's donor CANNOT give to its own patient
# (that is why they join the exchange). One row = one pair.
# A pair is incompatible for one of two reasons:
#   1. blood types do not fit, OR
#   2. blood fits, but the crossmatch is positive (the patient's body would attack that kidney).
def make_pairs(n_pairs=60, seed=42):
    rng = np.random.default_rng(seed)
    rows = []

    # Keep making random pairs. Throw away any pair whose donor already fits the patient.
    while len(rows) < n_pairs:
        patient_blood = rng.choice(BLOOD_TYPES, p=BLOOD_FREQS)
        donor_blood = rng.choice(BLOOD_TYPES, p=BLOOD_FREQS)
        patient_pra = str(rng.choice(PRA_LEVELS, p=PRA_FREQS))

        if blood_compatible(donor_blood, patient_blood):
            # Blood fits. They join only if the crossmatch is positive (tissue does not fit).
            crossmatch_positive = rng.random() < CROSSMATCH_POSITIVE_CHANCE[patient_pra]
            if not crossmatch_positive:
                continue  # they could transplant directly, so they would not join

        rows.append({
            "pair_id": len(rows),
            "patient_blood": str(patient_blood),
            "donor_blood": str(donor_blood),
            "patient_age": int(rng.integers(20, 71)),   # 20 to 70 years
            "donor_age": int(rng.integers(20, 66)),     # 20 to 65 years (living donors are adults)
            "patient_pra": patient_pra,
            "patient_hla": random_hla(rng),
            "donor_hla": random_hla(rng),
        })

    return pd.DataFrame(rows)


# Makes a table of past transplants and whether each one succeeded (1) or failed (0).
# In a real hospital this would be real past results. Here it is simulated.
def make_match_history(n_rows=2000, seed=0):
    rng = np.random.default_rng(seed)

    same_blood_group = rng.integers(0, 2, size=n_rows)          # 1 = donor and patient have the same blood type
    donor_age = rng.integers(20, 66, size=n_rows)
    patient_age = rng.integers(20, 71, size=n_rows)
    age_gap = np.abs(donor_age - patient_age)
    patient_pra_level = rng.choice([0, 1, 2], p=PRA_FREQS, size=n_rows)  # 0=low, 1=medium, 2=high
    # HLA mismatch made the same way as for real pairs: two random HLA types, then compare.
    hla_mismatch_count = np.array([hla_mismatch(random_hla(rng), random_hla(rng)) for _ in range(n_rows)])

    # True chance from the hidden rule, then randomness:
    # success happens with that chance, like flipping a weighted coin.
    chance = true_success_chance(same_blood_group, age_gap, donor_age, patient_pra_level, hla_mismatch_count)
    success = (rng.random(n_rows) < chance).astype(int)

    return pd.DataFrame({
        "same_blood_group": same_blood_group,
        "age_gap": age_gap,
        "donor_age": donor_age,
        "patient_pra_level": patient_pra_level,
        "hla_mismatch": hla_mismatch_count,
        "success": success,
    })

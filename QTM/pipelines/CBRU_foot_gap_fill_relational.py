from .gap_fill_relational import gap_fill_relational


# -------------------- Marker Definitions -------------------- #
# Define foot markers and rename them based on prefix in QTM
base_marker_names = [
    "RANL",
    "RANM",
    "RHEE",
    "RM1",
    "RM5",

    "LANL",
    "LANM",
    "LHEE",
    "LM1",
    "LM5"]

# Define hierarchy for reference markers in relational gap filling method
base_gap_fill_rules = {

    # Right Ankle Lateral
    "RANL": [
        ["RANM", "RHEE"],
        ["RANM", "RSHDP"],
        ["RHEE", "RSHDA"],
        ["RSHDP", "RSHDA"],
    ],

    # Right Ankle Medial
    "RANM": [
        ["RANL", "RHEE"],
        ["RANL", "RSHDP"],
        ["RHEE", "RSHDA"],
        ["RSHDP", "RSHDA"],
    ],

    # Right Heel
    "RHEE": [
        ["RANL", "RANM"],
        ["RANL", "RSHDP"],
        ["RANM", "RSHDA"],
        ["RSHDP", "RSHDA"],
    ],

    # Right 1st Metatarsal
    "RM1": [
        ["RANM", "RM5"],
        ["RANM", "RHEE"],
        ["RANL", "RM5"],
        ["RANL", "RANM"],
        ["RHEE", "RM5"],
    ],

    # Right 5th Metatarsal
    "RM5": [
        ["RANL", "RM1"],
        ["RANL", "RHEE"],
        ["RANL", "RANM"],
        ["RANM", "RM1"],
        ["RHEE", "RM1"],
    ],

    # Left Ankle Lateral
    "LANL": [
        ["LANM", "LHEE"],
        ["LANM", "LSHDP"],
        ["LHEE", "LSHDA"],
        ["LSHDP", "LSHDA"],
    ],

    # Left Ankle Medial
    "LANM": [
        ["LANL", "LHEE"],
        ["LANL", "LSHDP"],
        ["LHEE", "LSHDA"],
        ["LSHDP", "LSHDA"],
    ],

    # Left Heel
    "LHEE": [
        ["LANL", "LANM"],
        ["LANL", "LSHDP"],
        ["LANM", "LSHDA"],
        ["LSHDP", "LSHDA"],
    ],

    # Left 1st Metatarsal
    "LM1": [
        ["LANM", "LM5"],
        ["LANM", "LHEE"],
        ["LANL", "LM5"],
        ["LANL", "LANM"],
        ["LHEE", "LM5"],
    ],

    # Left 5th Metatarsal
    "LM5": [
        ["LANL", "LM1"],
        ["LANL", "LHEE"],
        ["LANL", "LANM"],
        ["LANM", "LM1"],
        ["LHEE", "LM1"],
    ],
}

def CBRU_foot_gap_fill_relational():
    gap_fill_relational(base_marker_names, base_gap_fill_rules)

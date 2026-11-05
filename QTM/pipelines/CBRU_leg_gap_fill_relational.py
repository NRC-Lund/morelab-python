from .gap_fill_relational import gap_fill_relational


# -------------------- Marker Definitions -------------------- #
# Define thigh markers and rename them based on prefix in QTM
base_marker_names = [
    "RGT",
    "RTHPP",
    "RTHPA",
    "RTHDP",
    "RTHDA",
    "RKNL",
    "RKNM",
    "RSHPA",
    "RSHPP",
    "RSHDA",
    "RSHDP",
    "RANL",
    "RANM",
    "LGT",
    "LTHPP",
    "LTHPA",
    "LTHDP",
    "LTHDA",
    "LKNL",
    "LKNM",
    "LSHPA",
    "LSHPP",
    "LSHDA",
    "LSHDP",
    "LANL",
    "LANM"]

# Define hierarchy for reference markers in relational gap filling method
base_gap_fill_rules = {

    "RGT": [
        ["RTHPP", "RTHPA"],
        ["RTHPP", "RTHDP"],
        ["RTHPA", "RTHDA"],
        ["RTHDP", "RTHDA"],
    ],


    "RTHPP": [
        ["RTHPA", "RTHDP"],
        ["RTHPA", "RTHDA"],
        ["RTHDP", "RTHDA"],
        ["RGT", "RTHPA"],
        ["RGT", "RTHDP"],
        ["RGT", "RTHDA"],
    ],


    "RTHPA": [
        ["RTHPP", "RTHDP"],
        ["RTHPP", "RTHDA"],
        ["RTHDP", "RTHDA"],
        ["RGT", "RTHPP"],
        ["RGT", "RTHDA"],
        ["RGT", "RTHDP"],
    ],


    "RTHDP": [
        ["RTHPP", "RTHPA"],
        ["RTHPP", "RTHDA"],
        ["RTHPA", "RTHDA"],
        ["RTHDA", "RKNL"],
        ["RTHDA", "RKNM"],
        ["RTHPA", "RKNL"],
        ["RTHPA", "RKNM"],
    ],


    "RTHDA": [
        ["RTHPP", "RTHPA"],
        ["RTHPP", "RTHDP"],
        ["RTHPA", "RTHDP"],
        ["RTHPA", "RKNL"],
        ["RTHPA", "RKNM"],
        ["RTHDP", "RKNL"],
        ["RTHDP", "RKNM"],
        ["RTHPP", "RKNL"],
        ["RTHPP", "RKNM"],
    ],


    "RKNL": [
        ["RKNM", "RTHDP"],
        ["RKNM", "RTHDA"],
        ["RTHDP", "RTHDA"],
        ["RTHPP", "RTHPA"],
    ],


    "RKNM": [
        ["RKNL", "RTHDP"],
        ["RKNL", "RTHDA"],
        ["RTHDP", "RTHDA"],
        ["RTHPP", "RTHPA"],
    ],


    "RSHPP": [
        ["RSHDP", "RSHPA"],
        ["RSHDA", "RSHDP"],
        ["RANM", "RSHDP"],
        ["RANL", "RSHDA"],
    ],


    "RSHPA": [
        ["RSHDA", "RSHPP"],
        ["RSHDA", "RSHPP"],
        ["RSHDP", "RSHDA"],
        ["RANM", "RSHDA"],
        ["RANL", "RANM"],
    ],


    "RSHDP": [
        ["RSHPP", "RSHPA"],
        ["RSHPP", "RSHDA"],
        ["RSHPA", "RSHDA"],
        ["RSHPA", "RANM"],
        ["RANL", "RANM"],
    ],


    "RSHDA": [
        ["RSHPP", "RSHPA"],
        ["RSHPP", "RSHDP"],
        ["RSHPA", "RSHDP"],
        ["RSHPA", "RANM"],
        ["RANL", "RANM"],
    ],


    "RANL": [
        ["RANM", "RSHDP"],
        ["RANM", "RSHDA"],
        ["RSHDP", "RSHDA"],
        ["RSHPP", "RSHDA"],
        ["RSHPA", "RSHDP"],
    ],


    "RANM": [
        ["RANL", "RSHDP"],
        ["RANL", "RSHDA"],
        ["RSHDP", "RSHDA"],
        ["RSHPP", "RSHDA"],
        ["RSHPA", "RSHDP"],
    ],

    "LGT": [
        ["LTHPP", "LTHPA"],
        ["LTHPP", "LTHDP"],
        ["LTHPA", "LTHDA"],
        ["LTHDP", "LTHDA"],
    ],

    "LTHPP": [
        ["LTHPA", "LTHDP"],
        ["LTHPA", "LTHDA"],
        ["LTHDP", "LTHDA"],
        ["LGT", "LTHPA"],
        ["LGT", "LTHDP"],
        ["LGT", "LTHDA"],
    ],

    "LTHPA": [
        ["LTHPP", "LTHDP"],
        ["LTHPP", "LTHDA"],
        ["LTHDP", "LTHDA"],
        ["LGT", "LTHPP"],
        ["LGT", "LTHDA"],
        ["LGT", "LTHDP"],
    ],

    "LTHDP": [
        ["LTHPP", "LTHPA"],
        ["LTHPP", "LTHDA"],
        ["LTHPA", "LTHDA"],
        ["LTHDA", "LKNL"],
        ["LTHDA", "LKNM"],
        ["LTHPA", "LKNL"],
        ["LTHPA", "LKNM"],
    ],

    "LTHDA": [
        ["LTHPP", "LTHPA"],
        ["LTHPP", "LTHDP"],
        ["LTHPA", "LTHDP"],
        ["LTHPA", "LKNL"],
        ["LTHPA", "LKNM"],
        ["LTHDP", "LKNL"],
        ["LTHDP", "LKNM"],
        ["LTHPP", "LKNL"],
        ["LTHPP", "LKNM"],
    ],

    "LKNL": [
        ["LKNM", "LTHDP"],
        ["LKNM", "LTHDA"],
        ["LTHDP", "LTHDA"],
        ["LTHPP", "LTHPA"],
    ],

    "LKNM": [
        ["LKNL", "LTHDP"],
        ["LKNL", "LTHDA"],
        ["LTHDP", "LTHDA"],
        ["LTHPP", "LTHPA"],
    ],

    "LSHPP": [
        ["LSHDP", "LSHPA"],
        ["LSHDA", "LSHDP"],
        ["LANM", "LSHDP"],
        ["LANL", "LSHDA"],
    ],

    "LSHPA": [
        ["LSHDA", "LSHPP"],
        ["LSHDA", "LSHPP"],
        ["LSHDP", "LSHDA"],
        ["LANM", "LSHDA"],
        ["LANL", "LANM"],
    ],

    "LSHDP": [
        ["LSHPP", "LSHPA"],
        ["LSHPP", "LSHDA"],
        ["LSHPA", "LSHDA"],
        ["LSHPA", "LANM"],
        ["LANL", "LANM"],
    ],

    "LSHDA": [
        ["LSHPP", "LSHPA"],
        ["LSHPP", "LSHDP"],
        ["LSHPA", "LSHDP"],
        ["LSHPA", "LANM"],
        ["LANL", "LANM"],
    ],

    "LANL": [
        ["LANM", "LSHDP"],
        ["LANM", "LSHDA"],
        ["LSHDP", "LSHDA"],
        ["LSHPP", "LSHDA"],
        ["LSHPA", "LSHDP"],
    ],

    "LANM": [
        ["LANL", "LSHDP"],
        ["LANL", "LSHDA"],
        ["LSHDP", "LSHDA"],
        ["LSHPP", "LSHDA"],
        ["LSHPA", "LSHDP"],
    ],
}

def CBRU_leg_gap_fill_relational():
    gap_fill_relational(base_marker_names, base_gap_fill_rules)

from .gap_fill_relational import gap_fill_relational

base_marker_names = [
    "RUAPA",
    "RUAPP",
    "RUADP",
    "RUADA",
    "RELBL",
    "RELBM",
    "RFAPP",
    "RFAPA",
    "RFADP",
    "RFADA",
    "RRAD",
    "RULN",
    "RHAND",

    "LUAPA",
    "LUAPP",
    "LUADP",
    "LUADA",
    "LELBL",
    "LELBM",
    "LFAPP",
    "LFAPA",
    "LFADP",
    "LFADA",
    "LRAD",
    "LULN",
    "LHAND"
]

base_gap_fill_rules = {

    # Right Upper Arm - Proximal Anterior
    "RUAPA": [
        ["RUAPP", "RUADA"],
        ["RUAPP", "RUADP"],
        ["RUADA", "RUADP"],
    ],

    # Right Upper Arm - Proximal Posterior
    "RUAPP": [
        ["RUAPA", "RUADP"],
        ["RUAPA", "RUADA"],
        ["RUADP", "RUADA"],
    ],

    # Right Upper Arm - Distal Posterior
    "RUADP": [
        ["RUAPP", "RUADA"],
        ["RUAPP", "RUAPA"],
        ["RUADA", "RELBL"],
    ],

    # Right Upper Arm - Distal Anterior
    "RUADA": [
        ["RUAPA", "RUADP"],
        ["RUAPA", "RUAPP"],
        ["RUADP", "RELBL"],
    ],

    # Right Elbow - Lateral
    "RELBL": [
        ["RUADP", "RELBM"],
        ["RELBM", "RUADA"],
        ["RUADA", "RUADP"],
    ],

    # Right Elbow - Medial
    "RELBM": [
        ["RUADP", "RELBL"],
        ["RELBL", "RUADA"],
        ["RUADA", "RUADP"],
    ],

    # Right Forearm - Proximal Posterior
    "RFAPP": [
        ["RFADA", "RFADP"],
        ["RFAPA", "RFADA"],
        ["RRAD", "RFADP"],
    ],

    # Right Forearm - Proximal Anterior
    "RFAPA": [
        ["RFAPP", "RFADA"],
        ["RFADA", "RFAPP"],
        ["RRAD", "RFADP"],
    ],

    # Right Forearm - Distal Posterior
    "RFADP": [
        ["RFAPP", "RFAPA"],
        ["RFAPP", "RFADA"],
        ["RFAPA", "RFAPP"],
        ["RRAD", "RFAPA"],
    ],

    # Right Forearm - Distal Anterior
    "RFADA": [
        ["RFAPP", "RFAPA"],
        ["RFAPP", "RFADP"],
        ["RFAPA", "RFAPP"],
        ["RRAD", "RFAPA"],
    ],

    # Right Radius
    "RRAD": [
        ["RFADP", "RULN"],
        ["RFADA", "RULN"],
        ["RFADP", "RFADA"],
        ["RFAPP", "RFADA"],
    ],

    # Right Ulna
    "RULN": [
        ["RFADP", "RRAD"],
        ["RFADA", "RRAD"],
        ["RFADP", "RFADA"],
        ["RFAPP", "RFADA"],
    ],

    # Right Hand
    "RHAND": [
        ["RRAD", "RULN"],
        ["RFADP", "RFADA"],
        ["RFAPP", "RFAPA"],
    ],

    # Left Upper Arm - Proximal Anterior
    "LUAPA": [
        ["LUAPP", "LUADA"],
        ["LUAPP", "LUADP"],
        ["LUADA", "LUADP"],
    ],

    # Left Upper Arm - Proximal Posterior
    "LUAPP": [
        ["LUAPA", "LUADP"],
        ["LUAPA", "LUADA"],
        ["LUADP", "LUADA"],
    ],

    # Left Upper Arm - Distal Posterior
    "LUADP": [
        ["LUAPP", "LUADA"],
        ["LUAPP", "LUAPA"],
        ["LUADA", "LELBL"],
    ],

    # Left Upper Arm - Distal Anterior
    "LUADA": [
        ["LUAPA", "LUADP"],
        ["LUAPA", "LUAPP"],
        ["LUADP", "LELBL"],
    ],

    # Left Elbow - Lateral
    "LELBL": [
        ["LUADP", "LELBM"],
        ["LELBM", "LUADA"],
        ["LUADA", "LUADP"],
    ],

    # Left Elbow - Medial
    "LELBM": [
        ["LUADP", "LELBL"],
        ["LELBL", "LUADA"],
        ["LUADA", "LUADP"],
    ],

    # Left Forearm - Proximal Posterior
    "LFAPP": [
        ["LFADA", "LFADP"],
        ["LFAPA", "LFADA"],
        ["LRAD", "LFADP"],
    ],

    # Left Forearm - Proximal Anterior
    "LFAPA": [
        ["LFAPP", "LFADA"],
        ["LFADA", "LFAPP"],
        ["LRAD", "LFADP"],
    ],

    # Left Forearm - Distal Posterior
    "LFADP": [
        ["LFAPP", "LFAPA"],
        ["LFAPP", "LFADA"],
        ["LFAPA", "LFAPP"],
        ["LRAD", "LFAPA"],
    ],

    # Left Forearm - Distal Anterior
    "LFADA": [
        ["LFAPP", "LFAPA"],
        ["LFAPP", "LFADP"],
        ["LFAPA", "LFAPP"],
        ["LRAD", "LFAPA"],
    ],

    # Left Radius
    "LRAD": [
        ["LFADP", "LULN"],
        ["LFADA", "LULN"],
        ["LFADP", "LFADA"],
        ["LFAPP", "LFADA"],
    ],

    # Left Ulna
    "LULN": [
        ["LFADP", "LRAD"],
        ["LFADA", "LRAD"],
        ["LFADP", "LFADA"],
        ["LFAPP", "LFADA"],
    ],

    # Left Hand
    "LHAND": [
        ["LRAD", "LULN"],
        ["LFADP", "LFADA"],
        ["LFAPP", "LFAPA"],
    ],
}

def CBRU_arm_gap_fill_relational():
    gap_fill_relational(base_marker_names, base_gap_fill_rules)

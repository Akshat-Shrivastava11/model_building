"""Run the jet-radius scan for one generated model.

Reads events.root and Meta.pkl from a model directory made by run_model and
writes JetRadius.pkl (JetRadiusDH.pkl with --dh-only) next to them: the model metadata, one row of metrics
per (event, truth jet, truth radius, radius), one row per event and radius for
the dijet system (with --dh-only only the dark-hadron jets), one row per dark quark
for the shape of the dark-hadron shower around it, and one row per event for the
two dark-quark showers (mT, mjj), as defined in radius.py.

    python3 JetRadiusOptimization/scan.py -d models/<model>
    python3 JetRadiusOptimization/scan.py -d models/<model> --truth-radii $(seq 0.2 0.2 2.0)
"""

import os
import pickle

import numpy as np
from magiconfig import ArgumentParser, ArgumentDefaultsRawHelpFormatter

from radius import (PT_MIN, check_clustering, dark_hadron_validation, dark_quark_shapes, event_scan, invisible_parts, load,
                    radius_scan, shower_masses)

ALWAYS_RADII = (0.8, 1.0)

if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__, formatter_class=ArgumentDefaultsRawHelpFormatter)
    parser.add_argument("-d", "--dir", required=True, help="model directory with events.root and Meta.pkl")
    parser.add_argument("--radii", type=float, nargs="+", default=np.round(np.arange(0.2, 2.05, 0.1), 1).tolist(), help="visible jet radii; 0.8 and 1.0 are always added")
    parser.add_argument("--truth-radii", type=float, nargs="+", default=[0.8], help="radii of the dark-hadron (truth) jets; 0.8 and 1.0 are always added")
    parser.add_argument("--pt-min", type=float, default=PT_MIN, help="minimum clustered jet pT [GeV]")
    parser.add_argument("--min-containment", type=float, default=0.95, help="fraction of a dark hadron's visible pT a jet must hold for the dark hadron to be complete in the jet (1 = every visible descendant)")
    parser.add_argument("--quark-max-dr", type=float, default=None, help="for the shower around the dark quarks: drop dark hadrons farther than this from both dark quarks (default: keep all)")
    parser.add_argument("--shape-radii", type=float, nargs="+", default=np.round(np.arange(0.1, 2.05, 0.1), 1).tolist(), help="initial-quark profile radii, independent of both clustering grids")
    parser.add_argument("--dh-only", action="store_true", help="study R_DH only: quark profiles and DH-jet validation, without visible jets or mass diagnostics")
    parser.add_argument("-o", "--output", default=None, help="output file (default: JetRadius.pkl, or JetRadiusDH.pkl with --dh-only, in the model directory)")
    parser.add_argument("-n", "--max-events", type=int, default=None, help="number of events")
    parser.add_argument("--check-clustering", action="store_true", help="first compare our R = 0.8 clustering with the stored GenFatJet and DarkHadronJet")
    args = parser.parse_args()
    # the standard radii 0.8 and 1.0 are always part of both grids
    args.radii = sorted({round(r, 3) for r in args.radii} | set(ALWAYS_RADII))
    args.truth_radii = sorted({round(r, 3) for r in args.truth_radii} | set(ALWAYS_RADII))
    args.shape_radii = sorted(set(args.shape_radii))
    if any(not np.isfinite(r) or r <= 0 for r in args.radii + args.truth_radii + args.shape_radii):
        parser.error("all radii must be finite and positive")
    if args.quark_max_dr is not None and (not np.isfinite(args.quark_max_dr) or args.quark_max_dr <= 0):
        parser.error("--quark-max-dr must be finite and positive")
    profile_fractions = np.round(np.arange(0.1, 1.05, 0.1), 1).tolist()

    with open(os.path.join(args.dir, "Meta.pkl"), "rb") as f:
        model = pickle.load(f)
    events = load(os.path.join(args.dir, "events.root"))
    if args.max_events is not None:
        events = events[: args.max_events]
    if args.check_clustering:
        for candidates, jets in (("GenCandidate", "GenFatJet"), ("DarkHadronCandidate", "DarkHadronJet")):
            if args.dh_only and candidates == "GenCandidate":
                continue
            print(jets, check_clustering(events, candidates, jets))

    invisible = invisible_parts(events, model)
    dh_jets, quark_matches = dark_hadron_validation(
        events, model["darkQuarkIDs"], args.truth_radii, profile_fractions, args.pt_min, args.quark_max_dr)
    output = {
        "model": model,
        "radii": args.radii,
        "truth_radii": args.truth_radii,
        "pt_min": args.pt_min,
        "min_containment": args.min_containment,
        "dh_only": args.dh_only,
        "quark_max_dr": args.quark_max_dr,
        "shape_radii": args.shape_radii,
        "profile_fractions": profile_fractions,
        "showers": shower_masses(events, model["darkQuarkIDs"], invisible, args.quark_max_dr),
        "quarks": dark_quark_shapes(events, model["darkQuarkIDs"], args.shape_radii, args.quark_max_dr, visible=True),
        "dh_jets": dh_jets,
        "quark_matches": quark_matches,
    }
    if not args.dh_only:
        output["metrics"] = radius_scan(events, args.radii, truth_radii=args.truth_radii,
                                        pt_min=args.pt_min, min_containment=args.min_containment)
    output["events"] = event_scan(events, [] if args.dh_only else args.radii, args.truth_radii, pt_min=args.pt_min,
                                  invisible=invisible)
    filename = args.output or os.path.join(args.dir, "JetRadiusDH.pkl" if args.dh_only else "JetRadius.pkl")
    with open(filename, "wb") as out:
        pickle.dump(output, out)

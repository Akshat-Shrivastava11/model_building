"""Containment and contamination of dark-hadron jets as a function of jet radius,
at two stages of the shower.

Truth jets are anti-kT jets of the dark hadrons (DarkHadronCandidate) at radius
R_DH; visible jets are anti-kT jets of the visible particles (GenCandidate) at
radius R. Both use pT > 15 GeV, so at R_DH = R = 0.8 they are the Delphes
DarkHadronJet and GenFatJet. For each (R_DH, R), each truth jet is matched
one-to-one to the visible jet that shares the most visible pT with it, and the
matched jet's pT is split by where it came from, using darkancestry (complete
and partial as defined below):

    f_full     from complete dark hadrons
    f_partial  from partial dark hadrons (some, but not enough, visible pT in the jet)
    f_nodh     from particles with no dark-hadron ancestor (ISR, UE, ...)

These add up to 1 (a particle descended from two dark hadrons would count for
both; there are none in the CMS benchmark model).

All scores are fractions of pT. For a truth jet T matched to a visible jet J,
with pT(S) the scalar pT sum over a set of particles S, V_d the visible
descendants of dark hadron d and V_T the union of V_d over the dark hadrons of T:

    d is complete in J  if  pT(V_d & J) >= min_containment * pT(V_d)
                        (default 0.95; 1 requires every visible descendant)

    acceptance = sum over complete d in T  of pT(V_d & J) / pT(V_T)
                 fraction of the truth jet's visible pT that J holds through
                 complete dark hadrons
    purity     = sum over complete d in J  of pT(V_d & J) / pT(J)  (= f_full)
                 fraction of J's pT from complete dark hadrons, of any truth jet
    quality    = acceptance * purity
    iou        = pT(V_T & J) / pT(V_T | J)
                 overlap of J with the truth jet's visible particles; does not
                 depend on min_containment

n_dh and n_full count the dark hadrons of T with visible descendants and the
complete ones. Truth jets with n_dh = 0 (only invisible decays) are skipped. An
unmatched truth jet has acceptance = quality = iou = 0 and no purity.

Jet shapes, with the DS_observables.py definitions (DeltaR in eta-phi):
    truth_r90/95/99  radius around the dark-hadron jet axis containing 90/95/99%
                     of pT(V_T), i.e. the inverse of the integrated jet shape
    psi_truth        Psi_T(R) = pT(V_T within R of that axis) / pT(V_T)
    jet_r90/95/99, jet_girth, jet_ptd, jet_major, jet_minor, jet_nconst
                     shapes of the matched visible jet J over its own constituents

event_scan adds one row per (event, radius) with the dijet system of the two
leading jets: its mass mjj and, for visible jets, the transverse mass mt with the
generator-level missing pT (as in the CMS semi-visible jet search),
    mt^2 = mjj^2 + 2 (sqrt(mjj^2 + pT_jj^2) MET - pT_jj . MET)
For truth jets (all dark hadrons, including the stable ones) mjj is the
reference: it approaches the mediator mass when R_DH holds the whole shower.
For the two leading visible jets it also stores the soft-drop mass (CMS
settings: beta = 0, z_cut = 0.1, R0 = R), to compare with the dark-hadron mass.
For truth jets mt uses only the visible parts of the dark hadrons (invisible_parts:
stable dark hadrons, and the stable descendants of those decaying to dark
hadrons) and their invisible parts as missing pT; shower_masses gives the same
mt and mjj for the two dark-quark showers, independent of R_DH.

check_clustering compares our clustering with the stored GenFatJet and
DarkHadronJet (scan.py --check-clustering).
"""

from collections import Counter

import awkward as ak
import fastjet
import numpy as np
from scipy.optimize import linear_sum_assignment

from common import DelphesSchema2, get_constituents_kernel, load_events
from darkancestry import dark_hadron_ancestry, genparticle_index
from DS_observables import calc_axis1_axis2, calculate_girth, calculate_ptD, radius_percentile

# same as GenFatJet and DarkHadronJet in cards/delphes_card_CMS.tcl
PT_MIN = 15.0

# one row per (event, truth jet, truth radius, radius); truth_pt is the truth
# jet's visible pT, jet_pt the scalar pT sum of the matched jet's constituents
COLUMNS = (
    "event", "truth_jet", "truth_radius", "radius", "matched", "n_dh", "n_full",
    "f_full", "f_partial", "f_nodh", "acceptance", "purity", "quality", "iou",
    "truth_pt", "jet_pt",
    # jet shapes (DS_observables.py): radii containing 90/95/99% of the pT, girth, pT^D, axes
    "truth_r90", "truth_r95", "truth_r99", "psi_truth",
    "jet_r90", "jet_r95", "jet_r99", "jet_girth", "jet_ptd", "jet_major", "jet_minor", "jet_nconst",
)

SHAPE_PCTS = (90, 95, 99)


def load(path):
    """Delphes events; DelphesSchema2 drops the fBits branches, which fastjet would otherwise read."""
    return load_events(path, schema=DelphesSchema2)


def cluster(particles, radius, pt_min=PT_MIN):
    """Anti-kT jets of the particles: constituent indices per event and jet."""
    jet_def = fastjet.JetDefinition(fastjet.antikt_algorithm, radius)
    # to_packed: fastjet clusters the whole underlying buffer, ignoring slices
    return fastjet.ClusterSequence(ak.to_packed(particles), jet_def).constituent_index(min_pt=pt_min)


def nudged(particles, nudge, rng):
    """The particles with each kinematic field multiplied by an independent factor 1 + nudge * N(0, 1)."""
    counts = ak.num(particles)
    n = int(ak.sum(counts))
    for field in ("PT", "Eta", "Phi", "Mass", "E", "Px", "Py", "Pz"):
        particles = ak.with_field(particles, particles[field] * ak.unflatten(1 + nudge * rng.standard_normal(n), counts), field)
    return particles


def event_metrics(descends, pt, no_dh, truth, jets, min_containment):
    """Rows of metrics for one event, one truth radius and one radius.

    descends: bool[n_dark_hadrons, n_particles], particle descends from dark hadron
    pt: particle pT; no_dh: particle has no dark-hadron ancestor
    truth: dark-hadron indices of each truth jet
    jets: constituent indices of each visible jet
    """
    if not truth:
        return []
    in_jet = np.zeros((len(jets), len(pt)), dtype=bool)
    for j, constituents in enumerate(jets):
        in_jet[j, constituents] = True
    jet_pt = in_jet @ pt

    # per (dark hadron, jet): how much of each dark hadron each jet captured
    captured_n = descends.astype(int) @ in_jet.T.astype(int)
    captured_pt = descends @ (in_jet * pt).T
    n_desc = descends.sum(axis=1)[:, None]
    if min_containment >= 1:
        full = captured_n == n_desc
    else:
        full = captured_pt >= min_containment * (descends @ pt)[:, None]
    full &= captured_n > 0
    partial = (captured_n > 0) & ~full
    with np.errstate(invalid="ignore", divide="ignore"):
        f_full = (full * captured_pt).sum(axis=0) / jet_pt
        f_partial = (partial * captured_pt).sum(axis=0) / jet_pt
        f_nodh = (in_jet * pt * no_dh).sum(axis=1) / jet_pt

    # one-to-one matching of truth jets to visible jets by shared visible pT
    truth_visible = np.array([descends[dh].any(axis=0) for dh in truth]).reshape(len(truth), -1)
    overlap = (truth_visible * pt) @ in_jet.T
    match = dict(zip(*linear_sum_assignment(-overlap))) if overlap.size else {}

    rows = []
    for t, dh in enumerate(truth):
        n_dh = int((n_desc[dh, 0] > 0).sum())
        if n_dh == 0:
            continue
        j = match.get(t)
        row = {"truth_jet": t, "jet": -1, "n_dh": n_dh, "truth_pt": float(truth_visible[t] @ pt)}
        if j is None or overlap[t, j] <= 0:
            row.update(matched=0, n_full=0, f_full=np.nan, f_partial=np.nan, f_nodh=np.nan,
                       acceptance=0.0, purity=np.nan, quality=0.0, iou=0.0, jet_pt=0.0)
        else:
            n_full = int(full[dh, j].sum())
            acceptance = (full[dh, j] * captured_pt[dh, j]).sum() / row["truth_pt"]
            iou = overlap[t, j] / (row["truth_pt"] + jet_pt[j] - overlap[t, j])
            row.update(jet=int(j), matched=1, n_full=n_full, f_full=f_full[j], f_partial=f_partial[j],
                       f_nodh=f_nodh[j], acceptance=acceptance, purity=f_full[j],
                       quality=acceptance * f_full[j], iou=iou, jet_pt=jet_pt[j])
        rows.append(row)
    return rows


def gather(particles, idx):
    """particles[event][idx[event][jet][k]] as an array[event][jet][k]."""
    counts = ak.to_numpy(ak.num(particles))
    offsets = np.concatenate([[0], np.cumsum(counts)[:-1]])
    flat = ak.flatten(particles)[ak.to_numpy(ak.flatten(idx + offsets, axis=None))]
    return ak.unflatten(ak.unflatten(flat, ak.flatten(ak.num(idx, axis=2))), ak.num(idx, axis=1))


def descendants(mask, n_dh):
    """bool[n_dh, n_particles]: the particle descends from dark hadron j (bit j of its ancestry mask)."""
    mask = ak.to_numpy(mask)
    return ((mask[None, :] >> np.arange(n_dh, dtype=np.uint64)[:, None]) & np.uint64(1)).astype(bool)


def truth_visible(masks, truth):
    """bool[event][truth jet][particle]: the particle descends from a dark hadron of the truth jet."""
    bits = ak.sum(np.uint64(1) << ak.values_astype(truth, np.uint64), axis=-1)
    return (masks[:, None] & bits[:, :, None]) != 0


def truth_jets(events, masks, truth):
    """Truth jets as jet records: axis = sum of their dark hadrons, constituents = their visible descendants."""
    in_truth = truth_visible(masks, truth)
    index = ak.broadcast_arrays(ak.local_index(events.GenCandidate)[:, None], in_truth)[0][in_truth]
    return jet_records(gather(events.GenCandidate, index), ak.sum(gather(events.DarkHadronCandidate, truth), axis=-1))


def jet_records(constituents, axis=None):
    """Jets with a Constituents field, as DS_observables.py's shape functions expect.

    axis: each jet's four-vector; default is the constituent sum
    """
    return ak.with_field(ak.sum(constituents, axis=-1) if axis is None else axis, constituents, "Constituents")


def jet_shapes(jets, radii=()):
    """Per-jet shape variables (lists per event), using the DS_observables.py definitions.

    DeltaR is in (eta, phi), as in DS_observables.py. Jets without constituents give NaN.
    """
    # empty jets (0/0) and rounding in the axes (sqrt of a tiny negative) only give NaN
    with np.errstate(invalid="ignore", divide="ignore"):
        shapes = {f"r{pct}": radius_percentile(jets, pct) for pct in SHAPE_PCTS}
        shapes["girth"] = calculate_girth(jets)
        shapes["ptd"] = calculate_ptD(jets)
        shapes["major"], shapes["minor"] = calc_axis1_axis2(jets)
        shapes["nconst"] = ak.num(jets.Constituents, axis=-1)
        # integrated jet shape Psi(r): fraction of the constituent pT within r of the axis
        dr, pt = jets.deltaR(jets.Constituents), jets.Constituents.pt
        for r in radii:
            shapes[f"psi_{r}"] = ak.sum(pt * (dr < r), axis=-1) / ak.sum(pt, axis=-1)
    return {k: ak.to_list(ak.fill_none(v, np.nan)) for k, v in shapes.items()}


# Pythia status of the outgoing particles of the hard process, here the two dark quarks of the mediator decay
HARD_STATUS = 23


def dark_quark_assignment(events, quark_ids, max_dr=None):
    """Shared reference partition, independent of the clustered radius. -1 means excluded."""
    gen = events.GenParticle
    is_quark = ak.unflatten(np.isin(np.abs(ak.flatten(gen.PID)), quark_ids), ak.num(gen)) & (gen.Status == HARD_STATUS)
    two = ak.to_numpy(ak.sum(is_quark, axis=1) == 2)
    quarks, hadrons = gen[is_quark][two], events.DarkHadronCandidate[two]
    pairs = ak.cartesian([hadrons, quarks], nested=True)
    dr = pairs["0"].deltaR(pairs["1"])
    nearest = ak.argmin(dr, axis=-1)
    near = True if max_dr is None else ak.min(dr, axis=-1) < max_dr
    assignment = nearest if max_dr is None else ak.where(near, nearest, -1)
    return np.flatnonzero(two), quarks, hadrons, assignment


def dark_quark_shapes(events, quark_ids, radii=(), max_dr=None, visible=False):
    """Shape of the dark-hadron shower around each of the two dark quarks of the hard process, as numpy columns.

    Every dark hadron (DarkHadronCandidate, stable ones included) is assigned to the nearer dark quark in (eta, phi),
    and dropped if max_dr is given and both quarks are farther. One row per dark quark: its pt and eta; n_dh, the number
    of its dark hadrons; mass, the invariant mass of their summed four-momenta (0 for an empty shower); r90, r95, r99, the radius around the quark containing that percentage of their pT; psi_<r>, the
    integrated jet shape Psi(r). With visible=True also vis_r90, vis_r95, vis_r99: the same radii for the visible
    descendants (GenCandidate, darkancestry) of the quark's dark hadrons. Events without exactly two such quarks are skipped.
    """
    event_ids, quarks, hadrons, assignment = dark_quark_assignment(events, quark_ids, max_dr)
    vis_names = tuple(f"vis_r{pct}" for pct in SHAPE_PCTS) if visible else ()
    if not len(event_ids):
        names = ("event", "quark", "pt", "eta", "n_dh", "mass", "r90", "r95", "r99") + vis_names
        return {k: np.array([], dtype=float) for k in names + tuple(f"psi_{r}" for r in radii)}
    constituents = ak.concatenate([hadrons[assignment == k][:, None] for k in (0, 1)], axis=1)
    shapes = jet_shapes(jet_records(constituents, axis=quarks), radii)
    columns = {
        "event": np.repeat(event_ids, 2),
        "quark": np.tile([0, 1], len(event_ids)),
        "pt": ak.flatten(quarks.pt),
        "eta": ak.flatten(quarks.eta),
        "n_dh": ak.flatten(ak.num(constituents, axis=-1)),
        "mass": ak.flatten(ak.sum(constituents, axis=-1).mass),
    }
    columns.update({k: np.ravel(v) for k, v in shapes.items() if k in ("r90", "r95", "r99") or k.startswith("psi_")})
    if visible:
        # bit j of each GenCandidate's mask: descends from DarkHadronCandidate j (same indices as hadrons)
        masks = dark_hadron_ancestry(events)[event_ids]
        index = ak.values_astype(ak.local_index(hadrons), np.uint64)
        descends = [(masks & ak.sum(np.uint64(1) << index[assignment == k], axis=-1)) != 0 for k in (0, 1)]
        candidates = events.GenCandidate[event_ids]
        visible_jets = jet_records(ak.concatenate([candidates[d][:, None] for d in descends], axis=1), axis=quarks)
        columns.update({f"vis_r{pct}": ak.flatten(ak.fill_none(radius_percentile(visible_jets, pct), np.nan))
                        for pct in SHAPE_PCTS})
    return {k: np.asarray(v, dtype=float) for k, v in columns.items()}


def shower_match_metrics(pt, assignment, jets):
    """Match two fixed shower sets to DH jets by maximum total shared scalar pT.

    Per shower: capture = shared pT / shower pT, purity = shared pT / jet pT,
    quality = capture * purity (0 if unmatched) and iou = shared pT / pT(shower | jet),
    all with scalar dark-hadron pT.

    Zero-overlap matches count as unmatched. Empty reference showers have undefined
    capture; nonempty unmatched showers have zero capture. Assignment -1 is allowed.
    """
    own = np.array([assignment == k for k in (0, 1)])
    total = own @ pt
    members = np.zeros((len(jets), len(pt)), dtype=bool)
    for j, idx in enumerate(jets):
        members[j, idx] = True
    overlap = (own * pt) @ members.T
    jet_pt = members @ pt
    match = dict(zip(*linear_sum_assignment(-overlap))) if overlap.size else {}
    best = np.argmax(overlap, axis=1) if len(jets) else [-1, -1]
    shared_best = bool(len(jets) and best[0] == best[1] and np.all(overlap[:, best[0]] > 0))
    rows = []
    for k in (0, 1):
        j = match.get(k, -1)
        if j >= 0 and overlap[k, j] <= 0:
            j = -1
        capture = overlap[k, j] / total[k] if j >= 0 else (0.0 if total[k] > 0 else np.nan)
        iou = overlap[k, j] / (total[k] + jet_pt[j] - overlap[k, j]) if j >= 0 else (0.0 if total[k] > 0 else np.nan)
        rows.append(dict(quark=k, jet=j, matched=int(j >= 0), shower_pt=total[k],
                         capture=capture, missed=1 - capture, iou=iou,
                         purity=overlap[k, j] / jet_pt[j] if j >= 0 else np.nan,
                         quality=capture * overlap[k, j] / jet_pt[j] if j >= 0 else capture,
                         n_contributing_jets=int(np.count_nonzero(overlap[k] > 0)),
                         shared_best_jet=int(shared_best)))
    return rows


def dark_hadron_validation(events, quark_ids, truth_radii, profile_fractions, pt_min=PT_MIN, max_dr=None):
    """DH-only clustered shapes and capture of the fixed quark-assigned shower.

    psi_<x> uses jet-assigned hadrons inside x*R_DH, normalized to those inside
    R_DH (Seymour-style, with pT weights). r90/95/99 use ALL jet constituents.
    The capture denominator is the FULL assigned shower, independent of R_DH.
    """
    event_ids, quarks, hadrons, assignment = dark_quark_assignment(events, quark_ids, max_dr)
    jet_columns = ("event", "jet", "truth_radius", "pt", "eta", "sumpt", "outside_fraction",
                   "r90", "r95", "r99") + tuple(f"psi_{x}" for x in profile_fractions)
    match_columns = ("event", "quark", "truth_radius", "pt", "eta", "jet", "matched", "shower_pt",
                     "capture", "missed", "iou", "purity", "quality", "axis_dr", "n_contributing_jets", "shared_best_jet")
    jet_rows, match_rows = [], []
    if len(event_ids):
        for r in truth_radii:
            indices = cluster(hadrons, r, pt_min)
            jets = jet_records(gather(hadrons, indices))
            shapes = jet_shapes(jets)
            distances = jets.deltaR(jets.Constituents)
            weights = jets.Constituents.pt
            total = ak.sum(weights, axis=-1)
            inside = ak.sum(weights * (distances < r), axis=-1)
            with np.errstate(invalid="ignore", divide="ignore"):
                profiles = {x: ak.to_list(ak.sum(weights * (distances < x * r), axis=-1) / inside)
                            for x in profile_fractions}
                outside = ak.to_list(1 - inside / total)
            for i, event_id in enumerate(event_ids):
                for j in range(len(jets[i])):
                    row = dict(event=event_id, jet=j, truth_radius=r, pt=float(jets[i, j].pt),
                               eta=float(jets[i, j].eta), sumpt=float(total[i, j]),
                               outside_fraction=outside[i][j])
                    row.update({f"r{p}": shapes[f"r{p}"][i][j] for p in SHAPE_PCTS})
                    row.update({f"psi_{x}": profiles[x][i][j] for x in profile_fractions})
                    jet_rows.append(row)
                rows = shower_match_metrics(ak.to_numpy(hadrons[i].pt), ak.to_numpy(assignment[i]),
                                            ak.to_list(indices[i]))
                for row in rows:
                    k, j = row["quark"], row["jet"]
                    row.update(event=event_id, truth_radius=r, pt=float(quarks[i, k].pt),
                               eta=float(quarks[i, k].eta),
                               axis_dr=float(quarks[i, k].deltaR(jets[i, j])) if j >= 0 else np.nan)
                    match_rows.append(row)
    columns = lambda rows, names: {c: np.asarray([row[c] for row in rows], dtype=float) for c in names}
    return columns(jet_rows, jet_columns), columns(match_rows, match_columns)


def radius_scan(events, radii, truth_radii=(0.8,), pt_min=PT_MIN, min_containment=0.95):
    """Metrics for every truth jet at every (truth radius, radius), as numpy columns."""
    # bit j of each GenCandidate's mask: descends from DarkHadronCandidate j
    masks = dark_hadron_ancestry(events)
    n_dh = ak.to_numpy(ak.num(events.DarkHadronCandidate))
    pt = events.GenCandidate.pt
    truth = {r: cluster(events.DarkHadronCandidate, r, pt_min) for r in truth_radii}
    visible = {r: cluster(events.GenCandidate, r, pt_min) for r in radii}

    # visible jets: their own shapes (axis = constituent sum)
    jet_shape = {r: jet_shapes(jet_records(gather(events.GenCandidate, visible[r]))) for r in radii}
    # truth jets: shapes of their visible descendants around the dark-hadron jet axis
    truth_shape = {r_dh: jet_shapes(truth_jets(events, masks, truth[r_dh]), radii) for r_dh in truth_radii}

    rows = []
    for i in range(len(events)):
        mask = ak.to_numpy(masks[i])
        descends = descendants(mask, n_dh[i])
        event_pt = ak.to_numpy(pt[i]).astype(np.float64)
        for r_dh in truth_radii:
            event_truth = [ak.to_numpy(t) for t in truth[r_dh][i]]
            ts = truth_shape[r_dh]
            for r in radii:
                jets = [ak.to_numpy(j) for j in visible[r][i]]
                js = jet_shape[r]
                for row in event_metrics(descends, event_pt, mask == 0, event_truth, jets, min_containment):
                    t, j = row["truth_jet"], row.pop("jet")
                    row.update({f"truth_r{p}": ts[f"r{p}"][i][t] for p in SHAPE_PCTS})
                    row["psi_truth"] = ts[f"psi_{r}"][i][t]
                    for k in ("r90", "r95", "r99", "girth", "ptd", "major", "minor", "nconst"):
                        row[f"jet_{k}"] = js[k][i][j] if j >= 0 else np.nan
                    rows.append(dict(row, event=i, truth_radius=r_dh, radius=r))
    return {c: np.array([row[c] for row in rows], dtype=float) for c in COLUMNS}


def invisible_parts(events, model):
    """Invisible four-momentum of every dark hadron (DarkHadronCandidate), as [event][hadron] fields px, py, pz, E.

    A dark hadron that is itself stable (model["stableIDs"], e.g. the stable dark pion 4900210), or whose daughters
    are all stable (invisible pi_v -> 51 51), is invisible as a whole. A dark hadron that decays to dark hadrons
    (rho_v -> pi_v pi_v, or the 3-body rho_v -> pi_v(stable) q qbar) is followed down its decay chain: its invisible
    part is the sum of its stable descendants. Dark hadrons decaying to Standard Model particles are visible (zero).
    """
    stable = {abs(int(x)) for x in model["stableIDs"]}
    dark = {abs(int(x)) for x in model["darkHadronIDs"]} - stable
    gen, hadrons = events.GenParticle, events.DarkHadronCandidate
    index = genparticle_index(hadrons.fUniqueID, gen.fUniqueID)
    offsets = np.concatenate([[0], np.cumsum(ak.to_numpy(ak.num(gen)))])
    pid = np.abs(ak.to_numpy(ak.flatten(gen.PID)))
    d1, d2 = (ak.to_numpy(ak.flatten(gen[d])) for d in ("D1", "D2"))
    p4 = np.stack([ak.to_numpy(ak.flatten(gen[f])).astype(float) for f in ("Px", "Py", "Pz", "E")], axis=1)

    def leaves(i, first, depth=0):
        """Global indices of the invisible parts of particle i (event offset first); [i] if all of it."""
        if pid[i] in stable:
            return [i]
        if d1[i] < 0 or depth > 10:
            return []
        kids = range(first + d1[i], first + d2[i] + 1)
        if all(pid[k] in stable for k in kids):
            return [i]
        return [k for kid in kids if pid[kid] in stable or pid[kid] in dark
                for k in ([kid] if pid[kid] in stable else leaves(kid, first, depth + 1))]

    event_of = np.repeat(np.arange(len(index)), ak.to_numpy(ak.num(index)))
    parts = np.zeros((len(event_of), 4))
    for n, (e, i) in enumerate(zip(event_of, ak.to_numpy(ak.flatten(index)))):
        found = leaves(offsets[e] + i, offsets[e])
        if found:
            parts[n] = p4[found].sum(axis=0)
    counts = ak.num(index)
    return ak.zip({f: ak.unflatten(parts[:, k], counts) for k, f in enumerate(("px", "py", "pz", "E"))})


def transverse_mass(px, py, pz, energy, met_x, met_y):
    """mT of a system (summed four-momentum) with the missing pT, CMS semi-visible jet definition."""
    m2 = np.maximum(energy**2 - px**2 - py**2 - pz**2, 0)
    e_t = np.sqrt(m2 + px**2 + py**2)
    return np.sqrt(np.maximum(m2 + 2 * (e_t * np.hypot(met_x, met_y) - px * met_x - py * met_y), 0))


def shower_masses(events, quark_ids, invisible, max_dr=None):
    """Per event, the two dark-quark showers (dark hadrons assigned to the nearer dark quark) as two jets:
    mjj of all their dark hadrons, and mt of their visible parts with the missing pT of all invisible parts
    (invisible_parts) of the event, the R_DH-independent reference for the dark-hadron jets' mT."""
    event_ids, _, hadrons, assignment = dark_quark_assignment(events, quark_ids, max_dr)
    if not len(event_ids):
        return {k: np.array([], dtype=float) for k in ("event", "mt", "mjj")}
    inv = invisible[event_ids]
    fields = {"px": "Px", "py": "Py", "pz": "Pz", "E": "E"}
    total = {f: ak.sum(hadrons[F][assignment >= 0], axis=-1) for f, F in fields.items()}
    vis = {f: ak.sum((hadrons[F] - inv[f])[assignment >= 0], axis=-1) for f, F in fields.items()}
    met_x, met_y = ak.sum(inv.px, axis=-1), ak.sum(inv.py, axis=-1)
    m2 = total["E"] ** 2 - total["px"] ** 2 - total["py"] ** 2 - total["pz"] ** 2
    columns = {"event": event_ids, "mjj": np.sqrt(np.maximum(m2, 0)),
               "mt": transverse_mass(vis["px"], vis["py"], vis["pz"], vis["E"], met_x, met_y)}
    return {k: ak.to_numpy(v).astype(float) for k, v in columns.items()}


EVENT_COLUMNS = ("event", "truth", "radius", "n_jets", "n_dh", "pt1", "pt2", "eta1", "eta2", "deta12", "mjj",
                 "met", "mt", "dphi_min", "msd1", "msd2")
# soft drop as in CMS (modified mass-drop tagger): beta = 0, z_cut = 0.1, R0 = the jet radius
SOFTDROP = {"beta": 0, "symmetry_cut": 0.1}


def softdrop_mass(constituents, radius):
    """Soft-drop mass of each jet ([event][jet][particle] -> [event][jet]): its constituents
    reclustered into one Cambridge/Aachen jet and groomed."""
    flat = ak.flatten(constituents, axis=1)   # one "event" per jet
    p4 = ak.zip({"px": flat.px, "py": flat.py, "pz": flat.pz, "E": flat.energy})
    sequence = fastjet.ClusterSequence(p4, fastjet.JetDefinition(fastjet.cambridge_algorithm, radius))
    groomed = sequence.exclusive_jets_softdrop_grooming(njets=1, R0=radius, **SOFTDROP)
    return ak.unflatten(groomed.msoftdrop, ak.num(constituents, axis=1))


def event_scan(events, radii, truth_radii=(), pt_min=PT_MIN, invisible=None):
    """Per event, for the two leading jets (by pT): their pT and eta (pt1, pt2, eta1, eta2), |eta1 - eta2|
    (deta12) and the dijet mass mjj; for visible jets also the generator-level missing pT (met, the same on
    every visible row of an event), the transverse mass mt, the smallest |dphi| between the missing pT and
    the two leading jets (dphi_min) and each jet's soft-drop mass msd1, msd2. Visible jets at each
    radius, truth (dark-hadron) jets at each truth radius (truth = 1; no soft drop). With invisible
    (invisible_parts), truth rows also have the dark-hadron-level mt: the two leading dark-hadron jets (all
    dark hadrons, ordered by pT) with only the visible parts of their dark hadrons, and as missing pT (met)
    the sum of the invisible parts of all dark hadrons of the event.
    Also n_jets, the number of jets above pt_min, and n_dh, the event's number of dark hadrons
    (DarkHadronCandidate, stable ones included; the same on every row of an event). Missing jets give NaN.
    """
    met = events.GenMissingET[:, 0]
    met_x, met_y = met.MET * np.cos(met.Phi), met.MET * np.sin(met.Phi)
    columns = {c: [] for c in EVENT_COLUMNS}
    n_dh = ak.num(events.DarkHadronCandidate)
    if invisible is not None:
        inv_x, inv_y = ak.sum(invisible.px, axis=-1), ak.sum(invisible.py, axis=-1)
        visible_dh = {f: events.DarkHadronCandidate[F] - invisible[f] for f, F in (("px", "Px"), ("py", "Py"), ("pz", "Pz"), ("E", "E"))}
    for is_truth, rs in ((0, radii), (1, truth_radii)):
        particles = events.DarkHadronCandidate if is_truth else events.GenCandidate
        for r in rs:
            indices = cluster(particles, r, pt_min)
            constituents = gather(particles, indices)
            jets = ak.sum(constituents, axis=-1)
            order = ak.argsort(jets.pt, ascending=False)
            lead = ak.pad_none(jets[order][:, :2], 2, axis=1)
            jj = lead[:, 0] + lead[:, 1]
            values = {"event": np.arange(len(events)), "truth": np.full(len(events), is_truth),
                      "radius": np.full(len(events), r), "n_jets": ak.num(jets), "n_dh": n_dh, "mjj": jj.mass,
                      "pt1": lead[:, 0].pt, "pt2": lead[:, 1].pt, "eta1": lead[:, 0].eta, "eta2": lead[:, 1].eta,
                      "deta12": abs(lead[:, 0].eta - lead[:, 1].eta)}
            if is_truth and invisible is not None:
                two = ak.num(jets) >= 2
                vis = {f: ak.sum(ak.sum(gather(v, indices[order][:, :2]), axis=-1), axis=-1) for f, v in visible_dh.items()}
                mt = transverse_mass(vis["px"], vis["py"], vis["pz"], vis["E"], inv_x, inv_y)
                values["mt"] = ak.where(two, mt, np.nan)
                values["met"] = np.hypot(inv_x, inv_y)
            if not is_truth:
                values["met"] = met.MET
                dphi = [abs((lead[:, k].phi - met.Phi + np.pi) % (2 * np.pi) - np.pi) for k in (0, 1)]
                values["dphi_min"] = np.fmin(ak.fill_none(dphi[0], np.nan), ak.fill_none(dphi[1], np.nan))
                values["mt"] = transverse_mass(jj.px, jj.py, jj.pz, jj.energy, met_x, met_y)
                msd = ak.pad_none(softdrop_mass(constituents[order][:, :2], r), 2, axis=1)
                values["msd1"], values["msd2"] = msd[:, 0], msd[:, 1]
            for c in EVENT_COLUMNS:
                v = values.get(c)
                columns[c].append(np.full(len(events), np.nan) if v is None else ak.to_numpy(ak.fill_none(v, np.nan)).astype(float))
    return {c: np.concatenate(v) for c, v in columns.items()}


def check_clustering(events, candidates, jets, radius=0.8, nudge=1e-6, trials=10):
    """Compare our clustering of events[candidates] with the stored events[jets].

    Delphes clustered the unrounded momenta; we cluster the float32 values
    stored in the file. In rare events anti-kT meets a near-tie that this
    rounding can tip. A mismatched event counts as "unstable" instead of a
    failure if nudging its inputs by a relative 1e-6 changes our own clustering.
    """
    def jet_sets(particles):
        return [Counter(tuple(sorted(ak.to_numpy(j))) for j in e) for e in cluster(particles, radius)]

    stats = {"jets": 0, "mismatched_jets": 0, "unstable_jets": 0}
    mismatched = {}
    for i, (mine, refs, uids) in enumerate(zip(jet_sets(events[candidates]), events[jets].Constituents.refs, events[candidates].fUniqueID)):
        stored = Counter(tuple(sorted(get_constituents_kernel(ak.to_numpy(r), ak.to_numpy(uids)))) for r in refs)
        stats["jets"] += len(refs)
        n_bad = max(sum(mine.values()), len(refs)) - sum((mine & stored).values())
        if n_bad:
            mismatched[i] = (n_bad, mine)
    rng = np.random.default_rng(1)
    for i, (n_bad, mine) in mismatched.items():
        unstable = any(jet_sets(nudged(events[candidates][i : i + 1], nudge, rng))[0] != mine for _ in range(trials))
        stats["unstable_jets" if unstable else "mismatched_jets"] += n_bad
    stats["passed"] = stats["mismatched_jets"] == 0
    return stats


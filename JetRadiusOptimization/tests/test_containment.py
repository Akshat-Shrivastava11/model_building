"""Small analytic showers: geometry, matching and normalization independently checked."""
import unittest
from types import SimpleNamespace

import awkward as ak
import numpy as np
import vector

from DS_observables import calculate_radius, radius_percentile
from JetRadiusOptimization import radius

vector.register_awkward()


def particles(events):
    # tuple: pt, eta, phi, mass; synthetic inputs do not depend on Delphes.
    return ak.zip({k: ak.Array([[p[i] for p in event] for event in events])
                   for i, k in enumerate(('pt', 'eta', 'phi', 'mass'))}, with_name='Momentum4D')


def sample(hadrons, quarks=None):
    if quarks is None:
        quarks = [[(100., 0., 0., 0.), (100., 0., 3., 0.)] for _ in hadrons]
    q = particles(quarks)
    q = ak.with_field(q, ak.ones_like(q.pt) * 4900101, 'PID')
    q = ak.with_field(q, ak.ones_like(q.pt) * 23, 'Status')
    return SimpleNamespace(GenParticle=q, DarkHadronCandidate=particles(hadrons))


class Matching(unittest.TestCase):
    def test_split_and_lost(self):
        rows = radius.shower_match_metrics(np.array([60., 30., 10., 80.]),
                                          np.array([0, 0, 0, 1]), [[0], [1], [3]])
        self.assertEqual(rows[0]['capture'], .6)
        self.assertEqual(rows[0]['missed'], .4)
        self.assertEqual(rows[0]['n_contributing_jets'], 2)
        self.assertEqual(rows[1]['capture'], 1.)

    def test_merge_keeps_unmatched_failure(self):
        rows = radius.shower_match_metrics(np.array([100., 80.]), np.array([0, 1]), [[0, 1]])
        self.assertEqual(rows[0]['capture'], 1.)
        self.assertAlmostEqual(rows[0]['purity'], 100/180)
        self.assertEqual(rows[1]['capture'], 0.)
        self.assertEqual(rows[1]['jet'], -1)
        self.assertTrue(all(r['shared_best_jet'] for r in rows))
        # shower 0 shares 100 of the jet's 180: iou = 100 / (100 + 180 - 100), quality = capture * purity
        self.assertAlmostEqual(rows[0]['iou'], 100/180)
        self.assertAlmostEqual(rows[0]['quality'], 100/180)
        self.assertEqual((rows[1]['iou'], rows[1]['quality']), (0., 0.))

    def test_excluded_hadron_is_contamination(self):
        row = radius.shower_match_metrics(np.array([60., 40.]), np.array([0, -1]), [[0, 1]])[0]
        self.assertEqual(row['capture'], 1.)
        self.assertEqual(row['purity'], .6)

    def test_empty_and_no_jets(self):
        rows = radius.shower_match_metrics(np.array([10.]), np.array([0]), [])
        self.assertEqual(rows[0]['capture'], 0.)
        self.assertTrue(np.isnan(rows[1]['capture']))
        self.assertTrue(np.isnan(rows[0]['purity']))

    def test_global_assignment(self):
        # Shared pT matrix [[6,5],[5,0]]: optimal is 0->1, 1->0, not greedy.
        rows = radius.shower_match_metrics(np.array([6., 5., 5.]), np.array([0, 0, 1]), [[0, 2], [1]])
        self.assertEqual([r['jet'] for r in rows], [1, 0])


class Shapes(unittest.TestCase):
    def test_clustered_profile_does_not_hide_lost_shower(self):
        ev = sample([[(80., 0., 0., 0.), (20., 0., .6, 0.), (100., 0., 3., 0.)]])
        q = radius.dark_quark_shapes(ev, [4900101], [.2, .8])
        np.testing.assert_allclose(q['psi_0.2'], [.8, 1.])
        np.testing.assert_allclose(q['r95'], [.6, 0.], atol=1e-7)
        jets, matches = radius.dark_hadron_validation(ev, [4900101], [.2, .8], [.5, 1.], pt_min=0.)
        np.testing.assert_allclose(jets['psi_1.0'], 1.)
        np.testing.assert_allclose(matches['capture'], [.8, 1., 1., 1.])
        np.testing.assert_allclose(matches['shower_pt'], 100.)
        self.assertGreater(matches['axis_dr'][2], 0.)
        self.assertTrue(np.all(jets['psi_0.5'] <= jets['psi_1.0']))

    def test_bounded_only_changes_reference(self):
        ev = sample([[(80., 0., 0., 0.), (20., 0., .6, 0.), (100., 0., 3., 0.)]])
        jets, matches = radius.dark_hadron_validation(ev, [4900101], [.8], [1.], 0., max_dr=.3)
        np.testing.assert_allclose(matches['capture'], 1.)
        np.testing.assert_allclose(matches['purity'], [.8, 1.])
        self.assertAlmostEqual(jets['sumpt'].sum(), 200.)

    def test_empty_first_shower_and_wrapped_phi(self):
        ev = sample([[(50., 0., -3.13, 0.)]],
                    [[(100., 0., 0., 0.), (100., 0., 3.13, 0.)]])
        q = radius.dark_quark_shapes(ev, [4900101], [.1])
        self.assertTrue(np.isnan(q['r95'][0]))
        self.assertAlmostEqual(q['r95'][1], 2*np.pi - 6.26)
        self.assertEqual(q['psi_0.1'][1], 1.)

    def test_no_valid_pair(self):
        ev = sample([[(50., 0., 0., 0.)]], [[(100., 0., 0., 0.)]])
        self.assertEqual(len(radius.dark_quark_shapes(ev, [4900101], [.1])['pt']), 0)
        jets, matches = radius.dark_hadron_validation(ev, [4900101], [.8], [1.])
        self.assertEqual(len(jets['pt']), 0)
        self.assertEqual(len(matches['pt']), 0)

    def test_threshold_removes_all_jets_without_dropping_showers(self):
        ev = sample([[(50., 0., 0., 0.), (50., 0., 3., 0.)]])
        jets, matches = radius.dark_hadron_validation(ev, [4900101], [.8], [1.], pt_min=1000.)
        self.assertEqual(len(jets['pt']), 0)
        np.testing.assert_array_equal(matches['capture'], [0., 0.])

    def test_event_indices_survive_invalid_event(self):
        ev = sample([[(50., 0., 0., 0.)], [(50., 0., 0., 0.)]],
                    [[(100., 0., 0., 0.)], [(100., 0., 0., 0.), (100., 0., 3., 0.)]])
        jets, matches = radius.dark_hadron_validation(ev, [4900101], [.8], [1.])
        np.testing.assert_array_equal(matches['event'], [1., 1.])
        np.testing.assert_array_equal(jets['event'], [1.])

    def test_shared_percentile_preserves_production_padding(self):
        constituents = particles([[], [(60., 0., 0., 0.), (40., 0., .5, 0.)]])[:, None]
        axes = particles([[(100., 0., 0., 0.)], [(100., 0., 0., 0.)]])
        jets = radius.jet_records(constituents, axes)
        self.assertEqual(ak.to_list(radius_percentile(jets, 90)), [[None], [.5]])
        self.assertEqual(ak.to_list(calculate_radius(jets, 90)), [[None, None], [.5, None]])


def decay_events(events):
    """GenParticle (pid, D1, D2, E along z) per event, and the GenParticle index of each dark-hadron candidate."""
    gen = ak.Array([[{'PID': p, 'D1': d1, 'D2': d2, 'Px': 0., 'Py': 0., 'Pz': e, 'E': e, 'fUniqueID': i + 1}
                     for i, (p, d1, d2, e) in enumerate(rows)] for rows, _ in events])
    hadrons = ak.Array([[{'fUniqueID': i + 1} for i in candidates] for _, candidates in events])
    return SimpleNamespace(GenParticle=gen, DarkHadronCandidate=hadrons)


class Invisible(unittest.TestCase):
    model = {'stableIDs': [51, 52, 53, 4900210], 'darkHadronIDs': [4900210, 4900111, 4900211, 4900113, 4900213]}

    def test_decay_chains(self):
        events = decay_events([
            ([(4900111, 1, 2, 10.), (51, -1, -1, 5.), (51, -1, -1, 5.)], [0]),            # pi_v -> 51 51: all
            ([(4900213, 1, 2, 30.), (4900211, 3, 4, 12.), (4900111, 5, 6, 18.),           # rho -> pi_inv pi_vis
              (51, -1, -1, 6.), (51, -1, -1, 6.), (5, -1, -1, 9.), (5, -1, -1, 9.)], [0]),
            ([(4900113, 1, 3, 30.), (4900210, -1, -1, 8.), (1, -1, -1, 11.), (1, -1, -1, 11.)], [0]),  # 3-body
            ([(4900210, -1, -1, 7.), (4900111, 2, 3, 20.), (1, -1, -1, 10.), (1, -1, -1, 10.)], [0, 1]),  # stable; visible
        ])
        energy = ak.to_list(radius.invisible_parts(events, self.model).E)
        self.assertEqual(energy, [[10.], [12.], [8.], [7., 0.]])

    def test_transverse_mass(self):
        # back-to-back pair without missing pT: mT = mjj; adding missing pT along x raises it
        self.assertAlmostEqual(radius.transverse_mass(0., 0., 0., 200., 0., 0.), 200.)
        self.assertGreater(radius.transverse_mass(0., 0., 0., 200., 50., 0.), 200.)


if __name__ == '__main__':
    unittest.main()

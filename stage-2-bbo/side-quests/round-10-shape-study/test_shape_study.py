"""Numerical checks for the grid bounds, source derivatives and training cutoffs."""
import unittest

import numpy as np

from archived_training import bound_peak
from f1_sources import SignedSources, grid_maximum
from folded_axis import FoldedAxis, design, square_grid_peak
from regional_shapes import SourceMixture
from study_data import PORTAL_MAX


class SurfaceTests(unittest.TestCase):
    def test_sign_reversed_hartmann_predicts_the_record_and_selects_the_better_adjacent_tick(self):
        from hartmann6 import portal_peak, score
        incumbent = [.216539, .157590, .452435, .276118, .307725, .659013]
        self.assertAlmostEqual(score(incumbent), 3.313639808687315, places=14)
        point = portal_peak()
        nearby = point.copy()
        nearby[0] = .201690
        values = score(np.stack([point, nearby]))
        self.assertGreater(values[0], values[1])
        self.assertAlmostEqual(values[0], 3.322368011393155, places=13)

    def test_concave_envelope_counts_testable_inputs_and_halves_the_largest_deficit(self):
        from concavity import concavity_allowance
        x = np.array([[0., 0.], [0., 1.], [1., 0.], [1., 1.], [.5, .5]])
        for centre, expected in ((-2., 1.), (2., 0.)):
            out = concavity_allowance(x, np.array([0., 0., 0., 0., centre]))
            self.assertEqual(out["testable_inputs"], 1)
            self.assertAlmostEqual(out["correction"], expected)

    def test_asymmetric_power_derivatives_and_unequal_slope_grid_peak(self):
        from f6_slopes import AxisPeak
        model = AxisPeak(2, split=True, free_power=True)
        model.params = np.array([1., .4000002, .7500008, 2., -2., -2., 2., 1.3])
        model.mean, model.sd = 0., 1.
        x = np.array([[.35, .80], [.5, .7], [.9, .95]])
        eps = 1e-6
        numerical = np.column_stack([(model.field(x, model.params + eps*v)
                                      - model.field(x, model.params - eps*v))/(2*eps)
                                     for v in np.eye(len(model.params))])
        np.testing.assert_allclose(model.jacobian(x, model.params), numerical, rtol=2e-6, atol=1e-8)
        # Unequal slopes make the farther legal tick optimal on both coordinates.
        np.testing.assert_array_equal(model.grid_peak(), [.400001, .75])

    def test_shared_quartic_recovers_signed_latent_across_zero(self):
        rng=np.random.default_rng(213)
        x=rng.uniform(size=(40,4))
        beta=np.array([.2,1.,-.3,.6,.4])
        latent=design(x,4)@beta
        self.assertLess(latent.min(),0.)
        self.assertGreater(latent.max(),0.)
        m=FoldedAxis(4,2).fit(x,latent**2)
        new=rng.uniform(size=(20,4))
        np.testing.assert_allclose(m.predict(new),(design(new,4)@beta)**2,rtol=1e-9,atol=1e-9)

    def test_squared_axis_grid_search_includes_interior_and_endpoint_extrema(self):
        axis=np.arange(1_000_000)/1e6
        for beta in (np.array([.8,1.5,-1.8,.5]), np.array([1.,.2,.03])):
            z=2*axis/PORTAL_MAX-1
            values=np.polynomial.legendre.legval(z,beta)**2
            peak,score=square_grid_peak(beta,1)
            self.assertEqual(peak[0],axis[np.argmax(values)])
            self.assertAlmostEqual(score,values.max(),places=11)

    def test_source_mixture_jacobian_matches_central_differences(self):
        rng=np.random.default_rng(804)
        x=rng.random((7,3))
        params=np.r_[[-.3,-.7],rng.random(6),rng.uniform(-1,.1,6)]
        for log in (False,True):
            model=SourceMixture(2,log)
            eps=1e-6
            by_column=[(model.field(x,params+h)-model.field(x,params-h))/(2*eps)
                       for h in np.eye(len(params))*eps]
            np.testing.assert_allclose(model.field(x,params,gradient=True),np.array(by_column).T,
                                       atol=2e-8,rtol=2e-6)

    def test_positive_mixture_bound_contains_dense_grid_and_has_legal_witness(self):
        m=SourceMixture(2,True)
        m.sign,m.scale=1.,1.
        m.params=np.r_[np.log([1.,1.4]),[.12,.71,.78,.34],np.log([.16,.09,.14,.21])]
        record=bound_peak(m,np.full(2,.45),tolerance=.0001,max_boxes=40000)
        axis=np.linspace(0,PORTAL_MAX,401)
        a,b=np.meshgrid(axis,axis)
        dense=m.predict(np.c_[a.ravel(),b.ravel()]).max()
        self.assertGreaterEqual(record["upper"]+1e-11,dense)
        self.assertLessEqual(record["gap"],.00011)
        witness=np.array(record["point"])
        self.assertTrue(np.array_equal(witness,witness.round(6)))
        self.assertAlmostEqual(m.predict(witness[None])[0],record["lower"],places=12)

    def test_oscillatory_envelope_bounds_outside_the_winning_patch(self):
        m=SignedSources(2,"product wave")
        m.shape=np.array([.40324512,.68532124,np.log(700.),38.])
        m.amplitude=np.array([1.,2.])
        record=grid_maximum(m,np.array([.6854,.6854]))
        self.assertTrue(record["certified"])
        self.assertEqual(record["point"],[.685321,.685321])
        self.assertLess(record["outside_upper"],record["score"])

    def test_power_sum_certificate_matches_simultaneous_endpoint_maximum(self):
        from f5_power_sums import certificate, matrix
        terms=[()]+[(k,) for k in range(1,5)]+[(k,k) for k in range(1,5)]
        weights=np.array([1.,2.,3.,4.])
        offsets=np.array([.2,.7,1.,1.4])
        coef=np.r_[sum(offsets**2),-2*weights*offsets,weights**2]
        check=certificate(terms,coef)
        self.assertTrue(check["certified_upper_corner"])
        self.assertAlmostEqual(check["fitted_corner_score"],(matrix(np.full((1,4),PORTAL_MAX),terms)@coef)[0])
        # A component favouring zero invalidates the sufficient common-corner argument.
        coef[1]=-10
        self.assertFalse(certificate(terms,coef)["certified_upper_corner"])

    def test_shared_coordinate_networks_ignore_permutations(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is in the dedicated neural environment")
        from train_networks import Surfaces
        tx=torch.tensor([[[.2,.4,.6,.8],[-.3,.25,.55,.75]]])
        for kind in ("deepset_free","deepset_square"):
            model=Surfaces(kind,4,tx,[2],[19],12,[1.3],[1.])
            first=model(tx).detach().numpy()
            swapped=model(tx[:,:,[3,1,0,2]]).detach().numpy()
            np.testing.assert_allclose(first,swapped,atol=1e-6)
            if kind=="deepset_square":
                self.assertTrue(np.all(first+1.3>=-1e-6))

    def test_single_index_is_invariant_perpendicular_to_its_direction(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is in the dedicated neural environment")
        from train_networks import Surfaces
        x=torch.tensor([[[.1,.4],[.35,-.3]]])
        model=Surfaces("single_index",2,x,[2],[91],8)
        w=model.direction.detach()[0]
        shift=.2*torch.stack([-w[1],w[0]])
        np.testing.assert_allclose(model(x).detach(),model(x+shift).detach(),atol=1e-6)

    def test_positive_network_raw_and_log_outputs_represent_the_same_surface(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is in the dedicated neural environment")
        from train_networks import Surfaces
        x=torch.linspace(-.9,.9,12).reshape(1,6,2)
        raw=Surfaces("positive_raw",2,x,[6],[43],offsets=[.7])
        log=Surfaces("positive_log",2,x,[6],[43],offsets=[.7])
        expected=log.log_source_sum(x).detach().exp().numpy()
        np.testing.assert_allclose(raw(x).detach().numpy()+.7,expected,rtol=1e-6)
        self.assertTrue(np.all(expected>0))

    def test_adding_axis_candidates_can_only_reduce_near_maximum_frequency(self):
        from return_noise import ResponseGP, additive_peak
        rng=np.random.default_rng(222)
        x=rng.uniform(size=(15,2))
        y=np.sin(4*x[:,0])-.4*x[:,1]
        gp=ResponseGP("additive","raw",.25,.15)
        result=additive_peak(gp,x,y,x[y.argmax()],.1,42,grid_size=33,draws=128)
        self.assertGreater(result["legal_combinations"],33**2)
        self.assertLessEqual(result["practical"],result["coarse_practical"])

    def test_neural_cutoff_and_batch_slices_are_independent(self):
        try:
            import torch
        except ImportError:
            self.skipTest("PyTorch is in the dedicated neural environment")
        from train_networks import Surfaces, prepare
        rng=np.random.default_rng(455)
        x=rng.uniform(size=(15,2))
        y=rng.normal(size=15)
        r=np.r_[np.zeros(5,int),np.arange(1,11)]
        altered=y.copy()
        altered[r>6]+=5000
        for kind in ("residual","radial"):
            def step(values):
                _,counts,tx,ty,mask,mean,scale=prepare(x,values,r,[6,10],[11])
                model=Surfaces(kind,2,tx,counts,[11,11],8)
                opt=torch.optim.AdamW(model.parameters(),lr=.001)
                for _ in range(3):
                    opt.zero_grad()
                    loss=((model(tx)-ty).square()*mask).sum(1)/mask.sum(1)
                    loss.sum().backward()
                    opt.step()
                return mean[0]+scale[0]*model(tx).detach().numpy()[0]
            np.testing.assert_array_equal(step(y),step(altered))


if __name__=="__main__":
    unittest.main()


import evaluate_model_suite
import pytest
from Experiments.exp3.mechanism_followup.analysis import pair_record,interval


def test_disagreement_compares_real_chosen_members_and_counts_ties():
    r=pair_record([2.,1.],[0.,1.],[4.,7.],0,1)
    assert r['disagreement'] and r['wm_pair_accuracy']==1 and r['physical_pair_accuracy']==0
    assert r['wm_vs_physical_choice_gain']==3
    tied=pair_record([2.,1.],[1.,1.],[4.,7.],0,1)
    assert tied['wm_pair_accuracy']==.5 and tied['wm_vs_physical_choice_gain']==1.5


def test_actual_near_ties_are_not_an_accuracy_success():
    r=pair_record([2.,1.],[0.,1.],[4.,4.000001],0,1)
    assert r['actual_near_tie'] and r['wm_pair_accuracy'] is None


def test_scene_equal_statistics_do_not_weight_repeated_origins_as_maps():
    protocol=dict(bootstrap_samples=100,bootstrap_seed=1,permutation_samples=100)
    a=interval([dict(scenario=1,x=1.),dict(scenario=2,x=3.)],'x',protocol)
    b=interval([dict(scenario=1,x=1.)]*10+[dict(scenario=2,x=3.)],'x',protocol)
    assert a==b and a['mean']==2 and a['maps']==2


def test_absent_metric_remains_unavailable():
    r=interval([dict(scenario=1,x=None)],'x',dict())
    assert r['maps']==0 and r['mean'] is None

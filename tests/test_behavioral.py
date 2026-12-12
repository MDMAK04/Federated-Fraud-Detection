import unittest
import pandas as pd
import numpy as np
from src.data import GROUPS, CATEGORIES, FEATURES, behavioral

class BehavioralTests(unittest.TestCase):
    def test_groups(self):
        self.assertEqual(len(set().union(*map(set,GROUPS.values()))),14)
        self.assertEqual(sum(map(len,GROUPS.values())),14)
        self.assertIn('shopping_pos',GROUPS[3])
        self.assertEqual(len(FEATURES),43)
        self.assertNotIn('cc_num',FEATURES)
        self.assertNotIn('is_fraud',FEATURES)
    def test_future_and_labels(self):
        d=pd.DataFrame({'trans_date_trans_time':pd.date_range('2020-01-01',periods=5,freq='h'),
            'amt':[10.,20.,30.,40.,50.],'city_pop':[100]*5,'dob':['1980-01-01']*5,
            'lat':[30.]*5,'long':[2.]*5,'merch_lat':[31.]*5,'merch_long':[3.]*5,
            'gender':['M']*5,'category':['shopping_pos']*5,'cc_num':['a']*5,'is_fraud':[0,0,1,0,1]})
        fit=np.array([True,True,False,False,False])
        x,_=behavioral(d,fit); z=d.copy();z.loc[4,'amt']=99999.;z['is_fraud']=1-z.is_fraud
        x2,_=behavioral(z,fit)
        np.testing.assert_allclose(x[:4],x2[:4]);self.assertEqual(x[0,FEATURES.index('has_history')],0)
        self.assertEqual(x[1,FEATURES.index('has_history')],1)

import json
from pathlib import Path
import unittest
import check
import reference

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = json.loads((ROOT / 'curriculum.json').read_text())

class PublicContracts(unittest.TestCase):
    pass

def make_case(lesson, case):
    def test(self):
        failures = check.evaluate(getattr(reference, lesson['function']), [case])
        self.assertEqual(failures, [], '\n'.join(failures))
    return test

for lesson in MANIFEST['lessons']:
    for item in json.loads((ROOT / lesson['cases']).read_text()):
        setattr(PublicContracts, 'test_' + lesson['id'] + '_' + item['name'], make_case(lesson, item))

class CheckerIntegrity(unittest.TestCase):
    def test_wrong_implementation_is_rejected(self):
        first = MANIFEST['lessons'][0]
        cases = json.loads((ROOT / first['cases']).read_text())
        self.assertTrue(check.evaluate(lambda *args: None, [cases[0]]))

    def test_starter_is_a_visible_todo(self):
        for lesson in MANIFEST['lessons']:
            starter = check.load(ROOT / lesson['exercise'])
            first = json.loads((ROOT / lesson['cases']).read_text())[0]
            failures = check.evaluate(getattr(starter, lesson['function']), [first])
            self.assertTrue(failures)
            self.assertIn('TODO', failures[0])

    def test_unexpected_error_is_a_failure(self):
        def broken(*args):
            raise RuntimeError('synthetic implementation failure')
        self.assertTrue(check.evaluate(broken,[{'name':'unexpected','args':[],'expected':0}]))

    def test_error_contract_is_required(self):
        self.assertTrue(check.evaluate(lambda *args:0,[{'name':'must_reject','args':[],'raises':'ValueError'}]))

    def test_recursive_comparison_rejects_bad_shapes(self):
        self.assertFalse(check.same({'x':[1]}, {'x':[1,2]}))
        self.assertFalse(check.same(True, 1))
        self.assertFalse(check.same(float('nan'), 0))
        self.assertFalse(check.same({'extra':1}, {}))

class MathematicalProperties(unittest.TestCase):
    def test_gradient_matches_central_difference(self):
        x, y, b, w, h = [-2., .5, 3.], [1., -1., 4.], .7, -.2, 1e-5
        def loss(intercept, slope):
            return reference.mean_squared_error(y, [intercept + slope*t for t in x])
        derivative = reference.linear_gradient(x, y, b, w)
        self.assertAlmostEqual(derivative['intercept'], (loss(b+h,w)-loss(b-h,w))/(2*h), places=6)
        self.assertAlmostEqual(derivative['slope'], (loss(b,w+h)-loss(b,w-h))/(2*h), places=6)

    def test_fit_beats_constant_on_unseen_linear_points(self):
        model = reference.fit_linear([-1,0,1], [-1,1,3], .1, 1000)
        predictions = [model['intercept'] + model['slope']*x for x in [-2,2]]
        self.assertLess(reference.mean_squared_error([-3,5], predictions), 1e-12)
        self.assertGreater(reference.mean_squared_error([-3,5], [1,1]), 1)

    def test_metric_count_conservation(self):
        for actual, predicted in [([1,0,1],[0,0,1]),([0,0],[1,1])]:
            metrics = reference.classification_metrics(actual,predicted)
            self.assertEqual(sum(metrics[k] for k in ['tp','fp','fn','tn']),len(actual))

"""Exact reference checks for signed arithmetic in the point verifier."""
import unittest
from fractions import Fraction
from itertools import product

import numpy as np

from check_point import UNIT, Enclosure, batch_norm, convolution, dyadics, exact_grid, linear


def assert_contains(test, interval, index, value):
    center = interval.center[index]
    test.assertLessEqual(Fraction(center-interval.radius, UNIT), value)
    test.assertLessEqual(value, Fraction(center+interval.radius, UNIT))


class PointArithmetic(unittest.TestCase):
    def test_weights_with_wide_exponent_range(self):
        weights = np.array([1.5, np.nextafter(np.float32(0),np.float32(1))],dtype=np.float32)
        nums,shift = dyadics(weights)
        self.assertEqual([Fraction(n,2**shift) for n in nums], list(map(lambda x:Fraction(float(x)),weights)))

    def test_signed_affine_uncertain_inputs(self):
        centers = np.array([[17,-11]],dtype=object)
        weights = np.array([[-2.25,.125],[.1,-.3]],dtype=np.float32)
        result = linear(centers,weights,4)
        for signs in product((-1,1), repeat=2):
            values = [Fraction(int(x)+s*4,UNIT) for x,s in zip(centers[0],signs)]
            for j,w in enumerate(weights):
                assert_contains(self,result,(0,j),sum(v*Fraction(float(k)) for v,k in zip(values,w)))

    def test_signed_batchnorm(self):
        data = np.array([[[1.25,-2.5]]],dtype=np.float32)
        # variance + epsilon is exactly four, so all true outputs are rational.
        g,b,m,v = [np.array([x],dtype=np.float32) for x in (-3.25,1.5,0.125,3.)]
        result = batch_norm(Enclosure(exact_grid(data),3),g,b,m,v,1.)
        for i in range(2):
            for sign in (-1,1):
                x = Fraction(float(data[0,0,i]))+Fraction(sign*3,UNIT)
                target = (x-Fraction(1,8))*Fraction(-13,8)+Fraction(3,2)
                assert_contains(self,result,(0,0,i),target)

    def test_convolution_padding_stride(self):
        image = np.arange(1,13,dtype=np.float32).reshape(1,3,4)
        w = np.array([[[[-1.,.5],[2.,-3.]]]],dtype=np.float32)
        result = convolution(Enclosure(exact_grid(image),0),w,{"pads":[1,0,0,1],"strides":[2,2]})
        x = np.pad(image,((0,0),(1,0),(0,1)))
        for y in range(2):
            for col in range(2):
                ref = sum(Fraction(float(x[0,2*y+a,2*col+b]))*Fraction(float(w[0,0,a,b]))
                          for a,b in product(range(2),repeat=2))
                assert_contains(self,result,(0,y,col),ref)


if __name__ == "__main__":
    unittest.main()

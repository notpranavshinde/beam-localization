"""Simply supported, 1 m rectangular beam. SI units."""
import numpy as np
from scipy.linalg import eigh
from functools import lru_cache

E, rho, b, h = 70e9, 2700., .03, .01
EI, mass = E*b*h**3/12, rho*b*h

@lru_cache(None)
def matrices(n):
    a = 1/n
    r = a*a
    k = EI/a**3*np.array([[12,6*a,-12,6*a],[6*a,4*r,-6*a,2*r],
                          [-12,-6*a,12,-6*a],[6*a,2*r,-6*a,4*r]])
    m = mass*a/420*np.array([[156,22*a,54,-13*a],[22*a,4*r,13*a,-3*r],
                             [54,13*a,156,-22*a],[-13*a,-3*r,-22*a,4*r]])
    K = np.zeros((2*n+2,)*2)
    M = np.zeros_like(K)
    for i in range(n):
        s = slice(2*i,2*i+4)
        K[s,s] += k
        M[s,s] += m
    free = np.delete(np.arange(len(K)),[0,2*n])
    return K,M,k,np.ix_(free,free)

def freq(zone=0, loss=0., probe=0., ratio=.1, n=40, offset=0):
    K,M,k,idx = matrices(n)
    K,M = K.copy(),M.copy()
    assert n%10 == 0 and 0 <= zone < 10 and 0 <= loss < 1
    start = zone*(n//10)+offset
    assert 0 <= start <= n-n//10
    for i in range(start,start+n//10):
        s = slice(2*i,2*i+4)
        K[s,s] -= loss*k
    j = 2*round(probe*n)
    assert np.isclose(j,2*probe*n)
    M[j,j] += mass*ratio
    return np.sqrt(eigh(K[idx],M[idx],eigvals_only=True,subset_by_index=[0,5]))/(2*np.pi)

if __name__ == '__main__':
    exact = np.arange(1,7)**2*np.pi/2*np.sqrt(EI/mass)
    for n in [20,40,80]:
        print(n, np.max(abs(freq(n=n)/exact-1)),freq(n=n))
    for p in [0,.5,.25]:
        print(p,1e6*(freq(2,.2,p)-freq(7,.2,p))/freq(probe=p))

print("Name: Namit Raj | USN: 1BF24CS190")
import numpy as np
r = np.random.default_rng(42)
X = np.array([[0,0],[0,1],[1,0],[1,1]])
y = np.array([0,1,1,0])
def predict(p):
    h = np.tanh(X@p[:6].reshape(2,3)+p[6:9])
    return h@p[9:12]+p[12]
def loss(p): return np.mean((y-predict(p))**2)
x = r.uniform(-1,1,(30,13)); v = np.zeros_like(x)
p = x.copy(); f = np.array([loss(q) for q in p])
for k in range(200):
    g = p[f.argmin()].copy()
    v = np.clip(.7*v+1.5*r.random(x.shape)*(p-x)
        +1.5*r.random(x.shape)*(g-x),-1,1)
    x += v
    z = np.array([loss(q) for q in x]); mask = z<f
    p[mask]=x[mask]; f[mask]=z[mask]
    if (k+1)%40==0: print(k+1,'MSE:',round(min(f),6))
g = p[f.argmin()]
print('Predictions:',np.round(predict(g),4))
print('Best MSE:',min(f))

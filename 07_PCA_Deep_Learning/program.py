print("Name: Namit Raj | USN: 1BF24CS190")
import numpy as np
r = np.random.default_rng(42)
X = np.array([[0,0],[0,1],[1,0],[1,1]])
y = np.array([0,1,1,0])
def predict(p):
    h=np.tanh(X@p[:8].reshape(2,4)+p[8:12])
    h=np.tanh(h@p[12:20].reshape(4,2)+p[20:22])
    return h@p[22:24]+p[24]
def loss(p): return np.mean((predict(p)-y)**2)
c=r.normal(0,.5,(12,25))
for k in range(300):
    f=np.array([loss(p) for p in c]); new=c.copy()
    for i in range(len(c)):
        ids=[(i-1)%len(c),i,(i+1)%len(c)]
        j=min(ids,key=lambda j:f[j])
        q=.4*c[i]+.6*c[j]+r.normal(0,.15,25)
        if loss(q)<f[i]: new[i]=q
    c=new
    if (k+1)%60==0: print(k+1,'Best loss:',min(map(loss,c)))
best=min(c,key=loss)
print('Predictions:',np.round(predict(best),4))
print('Best loss:',loss(best))

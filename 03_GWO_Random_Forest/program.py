print("Name: Namit Raj | USN: 1BF24CS190")
import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score
X,y = load_breast_cancer(return_X_y=True)
X,t,y,u = train_test_split(X,y,test_size=.25,random_state=42)
r = np.random.default_rng(42)
lo = np.array([50,3,2,1,.2])
hi = np.array([200,30,20,10,1.])
def loss(p):
    n,d,s,l = map(int,p[:4])
    m = RandomForestClassifier(n_estimators=n,max_depth=d,
        min_samples_split=s,min_samples_leaf=l,
        max_features=float(p[4]),random_state=42,n_jobs=2)
    m.fit(X,y)
    return 1-f1_score(u,m.predict(t))
w = r.uniform(lo,hi,(5,5))
best,score = None,float('inf')
for k in range(8):
    f = np.array([loss(p) for p in w])
    leaders = w[np.argsort(f)[:3]].copy()
    if min(f)<score: best,score=w[f.argmin()].copy(),min(f)
    a = 2*(1-k/8)
    w = np.clip(np.mean([q-(2*a*r.random(w.shape)-a)*
        abs(2*r.random(w.shape)*q-w) for q in leaders],axis=0),lo,hi)
    print(k+1, 'Best F1:',round(1-score,4))
print('Best parameters:',np.round(best,3))

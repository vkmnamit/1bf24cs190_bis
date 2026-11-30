print("Name: Namit Raj | USN: 1BF24CS190")
import numpy as np
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
X,y = load_iris(return_X_y=True)
X,t,y,u = train_test_split(X,y,test_size=.3,random_state=42,stratify=y)
s = StandardScaler(); X=s.fit_transform(X); t=s.transform(t)
r = np.random.default_rng(42)
options = [(4,), (8,), (8,4), (16,8)]
tau = np.ones(4)*.5; best=(-1,None)
for k in range(8):
    deposit=np.zeros(4)
    for i in range(3):
        j=r.choice(4,p=tau/tau.sum())
        m=MLPClassifier(hidden_layer_sizes=options[j],
            solver='lbfgs',max_iter=500,random_state=42)
        m.fit(X,y); acc=m.score(t,u)
        deposit[j]+=acc
        if acc>best[0]: best=(acc,options[j])
    tau=.8*tau+deposit
    print(k+1,'Best accuracy:',round(best[0],4))
print('Best hidden layers:',best[1])

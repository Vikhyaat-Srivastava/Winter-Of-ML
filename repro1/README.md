Claim : **On MNIST, with a two-layer ReLU network and dropout, Adam reaches a lower training cost than AdaGrad, RMSProp, SGD with momentum and AdaDelta.**


References : **Adam: A method for stochastic Optimization** by Diederik P. Kingma and Jimmy Lei Ba https://arxiv.org/pdf/1412.6980

Code Implementations : 1.  https://github.com/thetechdude124/Adam-Optimization-From-Scratch  , 2. https://machinelearningmastery.com/adam-optimization-from-scratch/




                       
**Creating the Adam Optimizer from scratch and comparing it to AdaGrad, SGD, AdaDelta, and RMSprop**




Paper's Input -> alpha = 0.001
                 Beta1 = 0.9
                 Beta2 = 0.999
                 Epsilon = 10^ -8

My Input     -> Alpha = 0.001
                Beta 1 = 0.85
                Beta 2 = 0.990
                Epsilon = 10^-8

Changing the Beta Values Beta 1 made the memory shorter for the direction step  and Beta 2 made the step size smaller
Reacts faster but the output may be noisy


class Adam(torch.optim.Optimizer):
  def __init__(self,params, lr=1e-3, betas=(0.85,0.990) , e = 1e-8):
    super().__init__(params, dict(lr=lr, betas=betas,e=e))
  
  @torch.no_grad()
  def step(self):
    for group in self.param_groups:
      b1,b2 = group["betas"]
      for p in group["params"]:
        if p.grad is None:
          continue
        s = self.state[p]
        if len(s)==0:
          s["m"],s["v"],s["t"]=torch.zeros_like(p), torch.zeros_like(p),0
        s["t"] +=1
        grad, m,v,t = p.grad, s["m"], s["v"], s["t"]
        s["m"] = b1*m + (1-b1) * grad
        s["v"] = b2*v + (1-b2) * grad**2

        m_hat = s["m"]/(1-b1**t)
        v_hat = s["v"]/(1-b2**t)
       ** # p = p - group["lr"] * m_hat/ (v_hat**0.5 + group["e"]) this line does not work
        p.addcdiv_(m_hat,v_hat**0.5 + group["e"], value =-group["lr"])

        
**This line does not works because it does not update the original parameter, it reassigns a local variable p


**Creating a convolutional Neural Network**



Paper's Input -> A neural network model with two fully connected
hidden layers with 1000 hidden units each and ReLU activation are used for this experiment with
minibatch size of 128.

My Input ->  A neural network model with two fully connected hidden layers having 512 hidden units each
and ReLU activation and a dropout layer of 0.5 with a minibatch size of 64

The dropout layer sets some neurons to 0 while training, so the results may differ because of that


**Other optimizers used:**

    "AdaGrad":     lr=0.01
    "RMSProp":     lr=1e-3
    "SGDNesterov": lr=0.01, momentum=0.9, nesterov= True
    "AdaDelta":    lr=1.0


**Results**

Adam : Training Loss : 0.3631
AdaGrad : Training Loss : 0.3294
RMSProp : Training Loss : 0.3703
SGDNesterov : Training Loss : 0.3408
AdaDelta : Training Loss : 0.4381


My Output: 


<img width="648" height="547" alt="repro one output" src="https://github.com/user-attachments/assets/47d967a8-df60-4272-8ce8-5301ca2e56e5" />




Paper's Output:


<img width="547" height="497" alt="Screenshot 2026-12-13 173248" src="https://github.com/user-attachments/assets/76a1c08d-d85d-4e1b-880c-dabe593eff75" />






**Conclusion:**

Adam has a better training cost than RMSProp and and AdaDelta, but SGDNesterov and AdaGrad have better training cost than Adam(for epoch = 10), the paper used 200 epochs which can affect the result


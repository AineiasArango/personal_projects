import numpy as np
import matplotlib.pyplot as plt
from scipy import optimize

#weights should be negative if coming from an inhibitory neuron
#Remember, the indices of the matrix entries are the opposite; w_01 is the effect of 1 on 0.
#So w_EI would be the inhibitory effect of the inhibitory neuron on the excitatory neuron.

#Neuron 0 and 1 are excitatory, while 2 is inhibitory

w_00 = w_11 = 1.6
w_01 = w_10 = 0.3
w_02 = w_12 = -1.3
w_20 = w_21 = 1.2
w_22 = 0.0
beta = 7.0   
theta = 0.5
I_0 = I_1 = 0.50
I_2 = 0.33

I_exts = np.array([I_0, I_1, I_2])
#r_0, r_1, r_2 = 0.05, 0.02, 0.02 #Initial conditions
#tau_0, tau_1, tau_2 = 0.02, 0.02, 0.01 #Time constants

def sigmoid_function(x, beta, theta):
    return np.divide(1, 1+np.exp(-beta*(x-theta)))

def Wilson_Cowan_model(activations, weights, I_exts, taus, beta, theta):
    neuron_input = weights @ activations + I_exts
    dr = np.divide((-activations + sigmoid_function(neuron_input, beta, theta)), taus)
    return dr

def fast_r_I(activations, weights, I_exts, beta, theta, index=2):
    neuron_input = weights @ activations + I_exts
    r_I = sigmoid_function(neuron_input, beta, theta)[index]
    return r_I

def nullcline0_equation(x, r_1, weights, I_exts, beta, theta):
    activations = np.zeros(3)
    activations[0] = x
    activations[1] = r_1
    activations[2] = fast_r_I(activations, weights, I_exts, beta, theta)
    neuron_input = weights @ activations + I_exts
    return -x + sigmoid_function(neuron_input[0], beta, theta)
    
def nullcline1_equation(x, r_0, weights, I_exts, beta, theta):
    activations = np.zeros(3)
    activations[0] = r_0
    activations[1] = x
    activations[2] = fast_r_I(activations, weights, I_exts, beta, theta)
    neuron_input = weights @ activations + I_exts
    return -x + sigmoid_function(neuron_input[1], beta, theta)

weights = np.array([[w_00, w_01, w_02], 
                   [w_10, w_11, w_12],
                   [w_20, w_21, w_22]])

#activations = np.array([r_0, r_1, r_2])
#taus = np.array([tau_0, tau_1, tau_2])

#activation[2] = fast_I(activation, weights, I_exts, taus, beta, theta, 2)
#r_list = []
#iterations = 4000
#delta_t = 0.0005

#for i in range(iterations):
    #r_list.append(activation)
    #activation = activation + Wilson_Cowan_model(activation, weights, I_exts, taus, beta, theta)*delta_t
    #activation[2] = fast_I(activation, weights, I_exts, taus, beta, theta, 2)

    
#r_list = np.array(r_list)

#plt.plot(r_list[:,0])
#plt.plot(r_list[:,1])
#plt.plot(r_list[:,2])


#Nullclines, we basically say tau_2 (inhibitory) is equal to zero (remember you are currently using it in a denominator).
#Basically, once you multiply the tau out, this basically has the effect of setting the derivative to zero.
#Therefore, everywhere is a nullcline for the inhibitory neuron so you don't have to worry about it.
#We currently care about the nullclines for the excitatory neurons.

#Basically, workout the r_I(r_1, r_2) function by using Newton, you want to do this for the r_1-r_2 plane between 0 and 1
#Now you have your r_I function, you can just plug it into the equations for the nullclines and plot them in the r_1-r_2 plane

#The equation to solve is r_2-sigmoid(w_20*r_0+w_21*r_1+w_22*r_2) = 0
#Solve on 2D grid

num = 501
nullcline0 = np.zeros(num)
x_0 = 0.5
for i, r_1 in enumerate(np.linspace(0,1,num=num)):
    nullcline0[i] = optimize.newton(nullcline0_equation, x_0, args=(r_1, weights, I_exts, beta, theta))

nullcline1 = np.zeros(num)
for i, r_0 in enumerate(np.linspace(0,1,num=num)):
    nullcline1[i] = optimize.newton(nullcline1_equation, x_0, args=(r_0, weights, I_exts, beta, theta))

x = np.linspace(0,1,num=num)

plt.plot(x, nullcline1, label="E1 nullcline")
plt.plot(nullcline0, x, label="E0 nullcline")
plt.legend()
plt.axis("square")


































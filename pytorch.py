# PYTORCH FOR DEEP LEARNING MAINLY ALSO FOR MACHINE LEARNING

import torch
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import time
#print(torch.__version__)





# INTRODUCTION TO TENSOR
# CREATING TENSORS
# SCALER
#
# scaler=torch.tensor(7)
# print(scaler)
# print(scaler.ndim)     # Number of dimensions
#
# # get tensor back in python int
# scaler.item()
#
#
# # vector
# vector=torch.tensor([7,7])
# print(vector)
#
# print(vector.ndim)
# print(vector.shape)
# print("\n")
#
#
# # MATRIX
# print("Now We Will Talk Bout Matrix: ")
# MATRIX=torch.tensor([[7,8],
#                     [9,10]])
# print(MATRIX)
# print(MATRIX.ndim)
# print(MATRIX[0])
# print(MATRIX.shape)
#
#
# #Tensor
# print("Now We Will Talk Bout Tensor: ")
# Tensor=torch.tensor([[[1,2,3],
#                       [3,6,9],
#                       [2,4,5]]])
#
# print(Tensor)
# print(Tensor.ndim)
# print(Tensor.shape)
# print(Tensor[0])
#
#
# # Random Tensors
# # Create a random tensor of size (3,4)
# print("\n")
# print("Now We Will Talk Bout Random Tensors: ")
# random_tensor=torch.rand(3,4)
# print(random_tensor)
#
#
# # Create a random tensor with similar shape to an image tensor
# rand_img_sz_tensor=torch.rand(size=(224,224,3)) # height,width,color channel (Red,green,blue)
# print("\n")
# print(rand_img_sz_tensor.shape,  rand_img_sz_tensor.ndim)
#
#
# # Zeros and Ones
# # Create a tensor of all zeros
# zeros=torch.zeros(size=(3,4))
# print(zeros)
#
# print("After multiplication: ")
# zeros*random_tensor
# print(zeros)
# print(zeros.dtype)
#
#
# # Creating a range of tensors and tensors like
# print("\n")
# range=torch.arange(0,11,step=2)
# print(range)
#
#
# # Creating tensors like
# ten_zeros=torch.zeros_like(range)
# print(ten_zeros)
#
#
# # Tensor Datatype
# float_32_tensor=torch.tensor([3.0,6.0,9.0],
#                              dtype=None,   # what datatype is the tensor
#                              device=None,   # what device is ur tensor on
#                              requires_grad=False)   # whether ot not to track gradiants with this tensors operations
#
# print(float_32_tensor)
# print(float_32_tensor.dtype)
#
# float_16_tensor=float_32_tensor.type(torch.float16)
# print(float_16_tensor)
#
# result=float_16_tensor * float_32_tensor
# print(result)
#
# int_32_tensor=torch.tensor([3,6,9],dtype=torch.long)
# print(int_32_tensor)
#
# result1=float_32_tensor * int_32_tensor
# print(result1)





# GETTING INFORMATION FORM TENSOR(TENSOR ATTRIBUTES)
# 1.Tensor not right datatype.to get right datatype from tensor,can use tensor.dtype
# 2.Tensor not right shape.to get shape from a tensor,can use tensor.shape
# 3.Tensor not in the right device.to get device from a tensor,can use tensor.device

# Create a Tensor
# some_tensor=torch.rand(3,4)
# print("Printing the the tensor that we created:", some_tensor)
#
# # Find out detail bout some tensor
# print(f"Datatype of Tensor: {some_tensor.dtype}")
# print(f"Shape of Tensor: {some_tensor.shape}")
# print(f"Device Tensor is on: {some_tensor.device}")
#
#
#
#
# # MANIPULATING TENSORS(TESNORS OPERATION)
# # create a tensor and add 10
# tensor=torch.tensor([1,2,3])
# print("\n")
# print(tensor)
# # add=tensor+10
# # print("Addition:",add)
#
# # multiply tensor by 10
# multiply=tensor * 10
# print("Multiplication: ",multiply)
#
# # subtract 10 from the tensor
# sub=tensor - 10
# print("Subtractiong: ",sub)
#
# add=torch.add(tensor,10)
# print(add)
#
# div=torch.div(tensor,2)
# print(div)





# Matrix mulplication.
# Two main ways of performing multiplication in neural networks and deep learning.
# 1.Element wise Multiplication
# 2.Matrix Multiplication (dot product)
#
# print("\n")
# print("Now Doing Element Wise Multiplication: ")
# print(tensor)
# print(tensor, "*", tensor)
# print(f"Equals: {tensor * tensor}")
#
# # Matrix multiplication
# result=torch.matmul(tensor,tensor)
# print(result)
#
# # Start the timer
# start_time = time.perf_counter()
#
# value=0
# for i in range(len(tensor)):
#     value += tensor[i] * tensor[i]
# value
#
# # Stop the timer immediately after the code finishes
# end_time = time.perf_counter()
#
# # Calculate the total time
# total_time = end_time - start_time
# print("The value is: ",value)
# print(f"Time taken (for-loop): {total_time:.10f} seconds")
#
# # Now time the PyTorch operation
# start_time = time.perf_counter()
# result = torch.matmul(tensor, tensor)
# end_time = time.perf_counter()
#
# total_time = end_time - start_time
# print(f"Time taken (matmul): {total_time:.10f} seconds")






# ONE OF THE MOST COMMON ERROR IN DEEP LEARNING:SHAPE ERRORS
# Shapes For Matrix Multiplication
# tensor_a=torch.tensor([[1,2],
#                       [3,4],
#                       [5,6]])
#
# tensor_b=torch.tensor([[7,10],
#                       [8,11],
#                       [9,12]])
#
# # torch.mm(tensor_a,tensor_b)  # torch.mm is the same as torch.matmul(its an alias for writting less code)
# #torch.matmul(tensor_a,tensor_b) #(Throws error bcuz the shape is 3*2 and 3*2)
#
# # TO FIX OUR TENSOR SHAPE ISSUES, WE CAN MANIPULATE THE SHAPE OF ONE OF OUR TENSORS USING TRANSPOSE.
#
# result=(tensor_a,tensor_a.shape
#         ,tensor_b,tensor_b.shape)
# print(result)
#
# result1=tensor_b.T,tensor_b.T.shape
# print("The transpose of B and also the transpose of B shape: ",result1)
#
# result3=torch.matmul(tensor_a,tensor_b.T)
# print("Tensor_a matmul with tensor_b.T: ",result3)
#
# output=result3.shape
# print(output)






# FINDING THE MIN,MAX,MEAN,SUM ETC(TENSOR AGGREGATION)
# Create a Tensor
# x=torch.arange(0,100,10)
# print(x)

# #find the min
# result_min=torch.min(x),x.min()
# print(result_min)
#
# #find the max
# result_max=torch.max(x),x.max()
# print(result_max)
#
# #find the mean (note: torch.mean() func requires a tensor of float 32 datatype to work
# result_mean=torch.mean(x.type(torch.float32))
# print(result_mean)
#
# # Find the sum
# result_sum=torch.sum(x),x.sum()
# print(result_sum)
#





# FINDING THE POSITIONAL MIN AND MAX
# x=torch.arange(1,100,10)
# print(x)

# Find the pos in tensor that has the min value with argmin -> returns index pos of target tensor where the min val occurs
# print(x.argmin()) # this will gimme the index.
# print(x[0]) # this will gimme the index value

# Find the pos in tensor that has the max value with argmax()
# print(x.argmax())
# print(x[9])





#RESGAPING,STACKING,SQUEZING AND UNSEQUEEZING TENSORS
#lets create a tensor
# x=torch.arange(1.,10.)
# print(x,x.shape)
#
# # #Add an extra dimension
# x_reshaped=x.reshape(1,9)
# print(x,x.shape)
#
# #change the view
# z=x.view(1,9)
# print(z,z.shape)
#
# #Changing z changing x(bcuz a view of tensor shares the same memory as the original)
# z[:,0]=5
# print(z,x)
#
# #stack tensor on top of each other
# x_stacked=torch.stack([x,x,x,x],dim=0)
# print("\n")
# print(x_stacked)
#
# #torch.squeez() - removes all single dimesnsions from a target tensor
# print("\n")
# print("Previous tensor",x_reshaped)
# print("Previous Shape",x_reshaped.shape)
# #remove extra dimension from x_reshaped
# x_squeezed=x_reshaped.squeeze()
# print("New tensor",x_squeezed)
# print("New shape",x_squeezed.shape)
#
# #torch.unsqueez() -adds a single dimension to a target tensor at a specific dim
# print("\n")
# print(f"Previous target: {x_squeezed}")
# print(f"previous shape: {x_squeezed.shape}")
# #add an extra dimension with an unsqueezed
# x_unsqueezed=x_squeezed.unsqueeze(dim=0)
# print(f" New tensor:{x_unsqueezed}")
# print(f"New shape: {x_unsqueezed.shape}")
#
#
# #torch.permute - rearrange the dimensions of a target tensor in a specified order
# x_original=torch.rand(size=(224,224,3)) #height,width,colour_channels
#
# #Permute the original tensor to rearrange the axis (or dim) order
# x_permuted=x_original.permute(2,0,1) #[colour,height,width]
# print("\n")
# print(f"previous shape: {x_original.shape}")
# print(f"New shape: {x_permuted.shape}")
#
# x_original[0,0,0]=728218
# result=x_original[0,0,0],x_permuted[0,0,0]
# print(result)






#INDEXING (SELECTING DATA FROM TENSOR)
#create a tensor
# x=torch.arange(1,10).reshape(1,3,3)
# print(x,x.shape)
#
# #lets index on our new twnsor
# print("\n")
# print(x[0])
#
# #lets index on middle bracket (dim=1)
# print(x[0][0])
#
# #lets index on the most inner bracket (last dim)
# print("\n")
# print(x[0][1][1])
#
# # u can also use (:) to select all of a target dim
# print(x[:,0])
#
# #get all values of 0th and 1st dim but only index 1 and 2nd dim
# print(x[:,:,2])
#
# #get all values of the 0 dim but only the 1 index value of 1st and 2nd dim
# print(x[:,1,1])
#
# #get index 0 of 0th and 1st dim and all values of 2nd dim
# print(x[0,0,:])
#
# # index on x to return 9
# print(x[0,2,2])
#
# #index on x to return 3,6,9
# print(x[:,:,2])







#Reproductibility (trying to take random out od random)
# random_tesnor_A=torch.rand(3,4)
# random_tesnor_B=torch.rand(3,4)
# print(random_tesnor_A)
# print("\n")
# print(random_tesnor_B)
# print("\n")
# print(random_tesnor_B == random_tesnor_A)

#lets make some random but reproducible tensors
#set the random seed
# RANDOM_SEED=42   #A seed sets the starting point for that algorithm
# torch.manual_seed(RANDOM_SEED)
# random_tensor_C=torch.rand(3,4)
# print(random_tensor_C)
#
# torch.manual_seed(RANDOM_SEED)
# random_tensor_D=torch.rand(3,4)
# print("\n")
# print(random_tensor_D)
#
# print("\n")
# print(random_tensor_C == random_tensor_D)







#CHECK FOR GPU ACCESS WITH PYTORCH (FOR MAC M1)
# Check if MPS backend is available
print(torch.backends.mps.is_available())

# Check if it is built and usable
print(torch.backends.mps.is_built())

# Select MPS device if available
device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

# # Example: create a tensor on MPS
# x = torch.ones(3, 3, device=device)
# print(x.device)  # should print "mps:0" if running on GPU


#PUTTING TENSORS AND MODELS ON THE GPU
#crate a tensor (default on the cpu)
tensor=torch.tensor([1,2,3],device="cpu")

#tensor not on gpu
print("\n")
print(tensor,tensor.device)

# move tensor to gpu if available
tensor_on_gpu=tensor.to(device)
print(tensor_on_gpu)






























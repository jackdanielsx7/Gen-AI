"""A concise introduction to TensorFlow tensors and basic operations.

Install dependencies with:
    pip install tensorflow numpy
"""

import numpy as np
import tensorflow as tf

print("TensorFlow Version:", tf.__version__)

# 1. Creating tensors
# Scalar tensor (0-D)
scalar = tf.constant(5)
print("Scalar:", scalar)

# Vector tensor (1-D)
vector = tf.constant([1, 2, 3, 4])
print("Vector:", vector)

# Matrix tensor (2-D)
matrix = tf.constant([[1, 2], [3, 4]])
print("Matrix:", matrix)

# Tensor with a specific data type
float_tensor = tf.constant([1, 2, 3], dtype=tf.float32)
print("Float tensor:", float_tensor)

# 2. Tensor attributes
x = tf.constant([[10, 20], [30, 40]])
print("Shape:", x.shape)
print("Data type:", x.dtype)
print("Rank (dimensions):", tf.rank(x).numpy())

# 3. Basic arithmetic operations
left = tf.constant([2, 4, 6])
right = tf.constant([1, 3, 5])
print("Addition:", tf.add(left, right))
print("Subtraction:", tf.subtract(left, right))
print("Multiplication:", tf.multiply(left, right))
print("Division:", tf.divide(left, right))

# 4. Matrix operations
m1 = tf.constant([[1, 2], [3, 4]])
m2 = tf.constant([[5, 6], [7, 8]])
print("Matrix multiplication:\n", tf.matmul(m1, m2))
print("Transpose:\n", tf.transpose(m1))

# 5. Tensor reshaping
values = tf.constant([1, 2, 3, 4, 5, 6])
reshaped = tf.reshape(values, (2, 3))
print("Reshaped tensor:\n", reshaped)

# 6. NumPy-to-TensorFlow conversion and back
np_array = np.array([10, 20, 30])
tensor = tf.convert_to_tensor(np_array)
print("Tensor:", tensor)
print("NumPy array:", tensor.numpy())

# 7. TensorFlow variables can be updated in place
variable = tf.Variable([1.0, 2.0, 3.0])
print("Initial variable:", variable)
variable.assign([4.0, 5.0, 6.0])
print("Updated variable:", variable)

# 8. Compile a function with tf.function
@tf.function
def tensor_add(a, b):
    """Return the elementwise sum of two compatible tensors."""
    return a + b

print("tf.function result:", tensor_add(tf.constant(10), tf.constant(20)))

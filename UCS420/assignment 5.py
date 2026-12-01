1)import numpy as np
a=np.array([10,20,30,40,50])
print("orignal array : ",a)
print("after adding 2 : ",a+2)
print("after multiplying by 3 : ",a*3)
print("after dividing by 2 : ",a/2)
//output:
orignal array :  [10 20 30 40 50]
after adding 2 :  [12 22 32 42 52]
after multiplying by 3 :  [ 30  60  90 120 150]
after dividing by 2 :  [ 5. 10. 15. 20. 25.]

2)import numpy as np
arr = np.array([1, 2, 3, 6, 4, 5])
print("Original array:", arr)
print("Reversed array:", arr[::-1])
//output
Original array: [1 2 3 6 4 5]
Reversed array: [5 4 6 3 2 1]

3)x = np.array([1, 2, 3, 4, 5, 1, 2, 1, 1, 1])
values, counts = np.unique(x, return_counts=True)
most_frequent = values[np.argmax(counts)]
indices = np.where(x == most_frequent)[0]
print("\nArray x:", x)
print("Most frequent value:", most_frequent)
print("Indices:", indices)
y = np.array([1, 1, 1, 2, 3, 4, 2, 4, 3, 3])
values, counts = np.unique(y, return_counts=True)
most_frequent = values[np.argmax(counts)]
indices = np.where(y == most_frequent)[0]
print("\nArray y:", y)
print("Most frequent value:", most_frequent)
print("Indices:", indices)
//output
Array x: [1 2 3 4 5 1 2 1 1 1]
Most frequent value: 1
Indices: [0 5 7 8 9]
Array y: [1 1 1 2 3 4 2 4 3 3]
Most frequent value: 1
Indices: [0 1 2]

4)import numpy as np
arr = np.array([[10, 20, 30],
                [40, 50, 60],
                [70, 80, 90]])
print("1st row, 2nd column:", arr[0, 1])
print("3rd row, 1st column:", arr[2, 0])
//output
1st row, 2nd column: 20
3rd row, 1st column: 70

5)import numpy as np
Your_Name = np.linspace(10, 100, 25)
print("Array:", Your_Name)
print("Dimensions:", Your_Name.ndim)
print("Shape:", Your_Name.shape)
print("Total elements:", Your_Name.size)
print("Data type:", Your_Name.dtype)
print("Total bytes:", Your_Name.nbytes)
transpose_array = Your_Name.reshape(1, 25).T
print("Transpose using reshape():")
print(transpose_array)
print("Transpose using T attribute:")
print(Your_Name.T)
//output
Array: [ 10.    13.75  17.5   21.25  25.    28.75  32.5   36.25  40.    43.75
  47.5   51.25  55.    58.75  62.5   66.25  70.    73.75  77.5   81.25
  85.    88.75  92.5   96.25 100.  ]
Dimensions: 1
Shape: (25,)
Total elements: 25
Data type: float64
Total bytes: 200
Transpose using reshape():
[[ 10.  ]
 [ 13.75]
 [ 17.5 ]
 [ 21.25]
 [ 25.  ]
 [ 28.75]
 [ 32.5 ]
 [ 36.25]
 [ 40.  ]
 [ 43.75]
 [ 47.5 ]
 [ 51.25]
 [ 55.  ]
 [ 58.75]
 [ 62.5 ]
 [ 66.25]
 [ 70.  ]
 [ 73.75]
 [ 77.5 ]
 [ 81.25]
 [ 85.  ]
 [ 88.75]
 [ 92.5 ]
 [ 96.25]
 [100.  ]]
Transpose using T attribute:
[ 10.    13.75  17.5   21.25  25.    28.75  32.5   36.25  40.    43.75
  47.5   51.25  55.    58.75  62.5   66.25  70.    73.75  77.5   81.25
  85.    88.75  92.5   96.25 100.  ]

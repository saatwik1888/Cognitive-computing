# 1. List Operations

L = [10, 20, 30, 40, 50, 60, 70, 80]

# i. Add 200 and 300
L.append(200)
L.append(300)
print("After adding:", L)

# ii. Remove 10 and 30
L.remove(10)
L.remove(30)
print("After removing:", L)

# iii. Sort in ascending order
L.sort()
print("Ascending order:", L)

# iv. Sort in descending order
L.sort(reverse=True)
print("Descending order:", L)


# 2. Tuple Operations

scores = (45, 89.5, 76, 45.4, 89, 92, 58, 45)

# i. Highest score and its index
highest = max(scores)
print("Highest score:", highest)
print("Index:", scores.index(highest))

# ii. Lowest score and its count
lowest = min(scores)
print("Lowest score:", lowest)
print("Count:", scores.count(lowest))

# iii. Reverse tuple and convert into list
reversed_list = list(scores[::-1])
print("Reversed list:", reversed_list)

# iv. Check if a score is present
num = float(input("Enter a score: "))

if num in scores:
    print("Score found at index:", scores.index(num))
else:
    print("Score is not present.")


# 3. Random Number Operations

import random

L = [random.randint(100, 900) for i in range(100)]

# i. Find all odd numbers
odd = [num for num in L if num % 2 != 0]
print("Odd numbers:", odd)
print("Count of odd numbers:", len(odd))

# ii. Find all even numbers
even = [num for num in L if num % 2 == 0]
print("Even numbers:", even)
print("Count of even numbers:", len(even))

# iii. Find all prime numbers
prime = []

for num in L:
    if num > 1:
        for i in range(2, int(num ** 0.5) + 1):
            if num % i == 0:
                break
        else:
            prime.append(num)

print("Prime numbers:", prime)
print("Count of prime numbers:", len(prime))


# 4. Set Operations

A = {34, 56, 78, 90}
B = {78, 45, 90, 23}

# i. Union of sets
print("Union:", A.union(B))

# ii. Intersection of sets
print("Intersection:", A.intersection(B))

# iii. Symmetric difference
print("Symmetric difference:", A.symmetric_difference(B))

# iv. Check subset and superset
print("Is A subset of B?", A.issubset(B))
print("Is B superset of A?", B.issuperset(A))

# v. Remove a specific score from A
X = int(input("Enter score to remove: "))

if X in A:
    A.remove(X)
    print("Updated set A:", A)
else:
    print("Score is not present in set A.")


# 5. Dictionary Operations

sample_dict = {
    "name": "Kelly",
    "age": 25,
    "salary": 8000,
    "city": "New york"
}

# Rename key 'city' to 'location'
sample_dict["location"] = sample_dict.pop("city")

print(sample_dict)
